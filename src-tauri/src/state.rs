use crate::db::Db;
use crate::error::{AppError, Result};
use crate::model::*;
use crate::oauth;
use crate::providers::{caldav::CalDav, google, google::Google, microsoft, microsoft::Microsoft, Connection};
use crate::vault::{Secret, Vault};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64};
use std::sync::Mutex;
use std::time::Duration;

const USER_AGENT: &str = concat!("Kala/", env!("CARGO_PKG_VERSION"));

pub struct AppState {
    pub db: Db,
    pub vault: Vault,
    pub http: reqwest::Client,
    /// Redirects disabled, so CalDAV decides for itself where a password may go.
    pub dav_http: reqwest::Client,
    /// Held across a refresh, which also stops two callers refreshing one account at once.
    pub tokens: tokio::sync::Mutex<HashMap<String, (String, i64)>>,
    pub sync_lock: tokio::sync::Mutex<()>,
    pub syncing: AtomicBool,
    pub last_sync_started: AtomicI64,
    pub oauth_cancel: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

fn client_builder() -> reqwest::ClientBuilder {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(10))
        // Generous, because this bounds the whole transfer: a large calendar on a
        // slow link that always timed out would never sync at all.
        .timeout(Duration::from_secs(120))
        .pool_idle_timeout(Duration::from_secs(60))
        .gzip(true)
}

impl AppState {
    pub fn new(db: Db) -> Result<Self> {
        let http = client_builder().build().map_err(|e| AppError::msg(e.to_string()))?;
        let dav_http = client_builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| AppError::msg(e.to_string()))?;
        Ok(AppState {
            db,
            vault: Vault::new(),
            http,
            dav_http,
            tokens: Default::default(),
            sync_lock: Default::default(),
            syncing: AtomicBool::new(false),
            last_sync_started: AtomicI64::new(0),
            oauth_cancel: Mutex::new(None),
        })
    }

    /// Settings saved in the app win; values compiled in at build time let a
    /// packager ship the app ready to use.
    pub fn oauth_config(&self) -> Result<OAuthConfig> {
        let get = |key: &str, built_in: Option<&str>| -> Result<String> {
            Ok(self
                .db
                .setting(key)?
                .filter(|v| !v.is_empty())
                .or_else(|| built_in.map(str::to_string))
                .unwrap_or_default())
        };
        Ok(OAuthConfig {
            google_client_id: get("google_client_id", option_env!("KALA_GOOGLE_CLIENT_ID"))?,
            google_client_secret: get("google_client_secret", option_env!("KALA_GOOGLE_CLIENT_SECRET"))?,
            microsoft_client_id: get("microsoft_client_id", option_env!("KALA_MICROSOFT_CLIENT_ID"))?,
        })
    }

    pub fn save_oauth_config(&self, config: &OAuthConfig) -> Result<()> {
        self.db.set_setting("google_client_id", config.google_client_id.trim())?;
        self.db.set_setting("google_client_secret", config.google_client_secret.trim())?;
        self.db.set_setting("microsoft_client_id", config.microsoft_client_id.trim())?;
        Ok(())
    }

    fn secret_for(&self, account: &Account) -> Result<Secret> {
        let blob = self
            .db
            .account_secret(&account.id)?
            .ok_or_else(|| AppError::NeedsAuth("Reconnect this account.".into()))?;
        self.vault.open(&blob)
    }

    async fn access_token(&self, account: &Account) -> Result<String> {
        let mut cache = self.tokens.lock().await;
        let now = chrono::Utc::now().timestamp();
        if let Some((token, expires)) = cache.get(&account.id) {
            if *expires > now + 60 {
                return Ok(token.clone());
            }
        }
        let Secret::Oauth { refresh_token } = self.secret_for(account)? else {
            return Err(AppError::NeedsAuth("Reconnect this account.".into()));
        };
        let client = oauth::client_for(&account.provider, &self.oauth_config()?)?;
        let tokens = oauth::refresh(&self.http, &client, &refresh_token).await?;
        // Microsoft rotates refresh tokens. Losing the new one would strand the account.
        if let Some(rotated) = tokens.refresh_token.filter(|t| *t != refresh_token) {
            let blob = self.vault.seal(&Secret::Oauth { refresh_token: rotated })?;
            self.db.set_account_secret(&account.id, &blob)?;
        }
        cache.insert(account.id.clone(), (tokens.access_token.clone(), now + tokens.expires_in));
        Ok(tokens.access_token)
    }

    pub async fn connect(&self, account: &Account) -> Result<Connection> {
        match account.provider.as_str() {
            PROVIDER_GOOGLE => Ok(Connection::Google(Google {
                http: self.http.clone(),
                token: self.access_token(account).await?,
                base: google::BASE.into(),
            })),
            PROVIDER_MICROSOFT => Ok(Connection::Microsoft(Microsoft {
                http: self.http.clone(),
                token: self.access_token(account).await?,
                base: microsoft::BASE.into(),
            })),
            PROVIDER_CALDAV => {
                let Secret::Password { password } = self.secret_for(account)? else {
                    return Err(AppError::NeedsAuth("Reconnect this account.".into()));
                };
                let server = account.server_url.as_deref().ok_or_else(|| AppError::msg("This account has no server address."))?;
                Ok(Connection::CalDav(self.caldav(server, &account.label, password)?))
            }
            _ => Err(AppError::msg("This account has nothing to connect to.")),
        }
    }

    pub fn caldav(&self, server: &str, username: &str, password: String) -> Result<CalDav> {
        Ok(CalDav {
            http: self.dav_http.clone(),
            base: crate::providers::caldav::validate_server_url(server)?,
            username: username.to_string(),
            password,
        })
    }
}
