//! OAuth 2.0 for native apps (RFC 8252): sign-in happens in the user's real
//! browser, the code comes back to a one-shot loopback listener, and PKCE binds
//! it to this process. Passwords never pass through the app.

use crate::error::{AppError, Result};
use crate::model::{OAuthConfig, PROVIDER_GOOGLE, PROVIDER_MICROSOFT};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::future::Future;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use url::Url;

const SIGN_IN_TIMEOUT: Duration = Duration::from_secs(300);

const DONE_PAGE: &str = "<!doctype html><meta charset=utf-8><title>Kala</title>\
<style>body{font:15px -apple-system,'Segoe UI',system-ui,sans-serif;display:grid;place-items:center;height:90vh;\
color:#1d1d1f;background:#fff}@media(prefers-color-scheme:dark){body{color:#f5f5f7;background:#1c1c1e}}\
div{text-align:center}h1{font-size:19px;font-weight:600;margin:0 0 6px}p{margin:0;opacity:.65}</style>\
<div><h1>You're connected</h1><p>You can close this tab and return to Kala.</p></div>";

const FAILED_PAGE: &str = "<!doctype html><meta charset=utf-8><title>Kala</title>\
<style>body{font:15px -apple-system,'Segoe UI',system-ui,sans-serif;display:grid;place-items:center;height:90vh}\
div{text-align:center}h1{font-size:19px;font-weight:600;margin:0 0 6px}p{margin:0;opacity:.65}</style>\
<div><h1>Sign-in didn't finish</h1><p>Return to Kala to try again.</p></div>";

#[derive(Debug, Clone, PartialEq)]
pub struct Client {
    pub provider: &'static str,
    pub client_id: String,
    pub client_secret: Option<String>,
    pub auth_url: &'static str,
    pub token_url: &'static str,
    pub scopes: &'static str,
    /// Whether the redirect must say `localhost` (Microsoft) or `127.0.0.1` (Google).
    pub redirect_host: &'static str,
    pub extra_auth_params: &'static [(&'static str, &'static str)],
}

pub fn client_for(provider: &str, config: &OAuthConfig) -> Result<Client> {
    let not_set = || AppError::msg("This provider needs a client ID. Add one in the connect dialog.");
    match provider {
        PROVIDER_GOOGLE => {
            if config.google_client_id.is_empty() {
                return Err(not_set());
            }
            Ok(Client {
                provider: PROVIDER_GOOGLE,
                client_id: config.google_client_id.clone(),
                client_secret: Some(config.google_client_secret.clone()).filter(|s| !s.is_empty()),
                auth_url: "https://accounts.google.com/o/oauth2/v2/auth",
                token_url: "https://oauth2.googleapis.com/token",
                scopes: "openid email https://www.googleapis.com/auth/calendar.events https://www.googleapis.com/auth/calendar.calendarlist.readonly",
                redirect_host: "127.0.0.1",
                // select_account makes it possible to add a second Google
                // account; consent is what guarantees a refresh token.
                extra_auth_params: &[("access_type", "offline"), ("prompt", "select_account consent")],
            })
        }
        PROVIDER_MICROSOFT => {
            if config.microsoft_client_id.is_empty() {
                return Err(not_set());
            }
            Ok(Client {
                provider: PROVIDER_MICROSOFT,
                client_id: config.microsoft_client_id.clone(),
                client_secret: None,
                auth_url: "https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
                token_url: "https://login.microsoftonline.com/common/oauth2/v2.0/token",
                scopes: "offline_access openid email User.Read Calendars.ReadWrite",
                redirect_host: "localhost",
                extra_auth_params: &[("prompt", "select_account")],
            })
        }
        _ => Err(AppError::msg("Unknown provider.")),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tokens {
    pub access_token: String,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default = "default_expiry")]
    pub expires_in: i64,
}

fn default_expiry() -> i64 {
    3000
}

#[derive(Deserialize)]
struct TokenError {
    #[serde(default)]
    error: String,
    #[serde(default)]
    error_description: Option<String>,
}

fn random_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| AppError::msg(e.to_string()))?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

fn challenge_for(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()))
}

fn authorize_url(client: &Client, redirect_uri: &str, state: &str, challenge: &str) -> Result<Url> {
    let mut url = Url::parse(client.auth_url)?;
    {
        let mut q = url.query_pairs_mut();
        q.append_pair("client_id", &client.client_id)
            .append_pair("redirect_uri", redirect_uri)
            .append_pair("response_type", "code")
            .append_pair("scope", client.scopes)
            .append_pair("state", state)
            .append_pair("code_challenge", challenge)
            .append_pair("code_challenge_method", "S256");
        for (k, v) in client.extra_auth_params {
            q.append_pair(k, v);
        }
    }
    Ok(url)
}

/// Runs the whole browser sign-in. `open_browser` opens the URL it is given;
/// `cancel` resolves if the user gives up in the app.
pub async fn sign_in<F, C>(http: &reqwest::Client, client: &Client, open_browser: F, cancel: C) -> Result<Tokens>
where
    F: FnOnce(&str) -> Result<()>,
    C: Future<Output = ()>,
{
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .map_err(|e| AppError::msg(format!("Couldn't start the sign-in listener: {e}")))?;
    let port = listener.local_addr().map_err(|e| AppError::msg(e.to_string()))?.port();
    let redirect_uri = format!("http://{}:{port}", client.redirect_host);
    let state = random_token()?;
    let verifier = random_token()?;
    let url = authorize_url(client, &redirect_uri, &state, &challenge_for(&verifier))?;
    open_browser(url.as_str())?;

    let code = tokio::select! {
        result = await_code(&listener, &state) => result?,
        () = cancel => return Err(AppError::Cancelled),
        () = tokio::time::sleep(SIGN_IN_TIMEOUT) => {
            return Err(AppError::msg("Sign-in timed out. Please try again."));
        }
    };
    exchange_code(http, client, &code, &redirect_uri, &verifier).await
}

async fn await_code(listener: &TcpListener, state: &str) -> Result<String> {
    loop {
        let Ok((stream, _)) = listener.accept().await else { continue };
        if let Some(result) = handle_redirect(stream, state).await {
            return result;
        }
    }
}

/// Returns None for requests that aren't our redirect (favicon fetches, stray
/// local connections, a wrong `state`), so they can't abort a real sign-in.
async fn handle_redirect(mut stream: TcpStream, state: &str) -> Option<Result<String>> {
    let mut buf = vec![0u8; 8192];
    let mut len = 0;
    while len < buf.len() {
        let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf[len..])).await;
        match read {
            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
            Ok(Ok(n)) => len += n,
        }
        if buf[..len].windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let request = String::from_utf8_lossy(&buf[..len]);
    let target = request.lines().next()?.strip_prefix("GET ")?.split_whitespace().next()?;
    let url = Url::parse(&format!("http://localhost{target}")).ok();
    let param = |name: &str| {
        url.as_ref()?.query_pairs().find(|(k, _)| k == name).map(|(_, v)| v.into_owned())
    };

    if param("state").as_deref() != Some(state) {
        respond(&mut stream, "404 Not Found", "").await;
        return None;
    }
    if let Some(error) = param("error") {
        respond(&mut stream, "200 OK", FAILED_PAGE).await;
        let result = if error == "access_denied" {
            AppError::Cancelled
        } else {
            let detail = param("error_description").unwrap_or(error);
            AppError::msg(format!("Sign-in failed: {detail}"))
        };
        return Some(Err(result));
    }
    match param("code") {
        Some(code) => {
            respond(&mut stream, "200 OK", DONE_PAGE).await;
            Some(Ok(code))
        }
        None => {
            respond(&mut stream, "400 Bad Request", FAILED_PAGE).await;
            None
        }
    }
}

async fn respond(stream: &mut TcpStream, status: &str, body: &str) {
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes()).await;
    let _ = stream.shutdown().await;
}

async fn token_request(http: &reqwest::Client, client: &Client, mut form: Vec<(&str, &str)>) -> Result<Tokens> {
    form.push(("client_id", &client.client_id));
    if let Some(secret) = &client.client_secret {
        form.push(("client_secret", secret));
    }
    let resp = http.post(client.token_url).form(&form).send().await?;
    let status = resp.status();
    let body = resp.text().await?;
    if status.is_success() {
        return serde_json::from_str(&body).map_err(|_| AppError::msg("The sign-in server sent an unexpected reply."));
    }
    let err: TokenError = serde_json::from_str(&body).unwrap_or(TokenError { error: String::new(), error_description: None });
    let detail = err.error_description.unwrap_or_else(|| err.error.clone());
    if err.error == "invalid_grant" {
        return Err(AppError::NeedsAuth("Sign-in expired. Reconnect this account.".into()));
    }
    if status.is_server_error() {
        return Err(AppError::msg("The sign-in server is having trouble. Trying again shortly."));
    }
    Err(AppError::msg(format!("Sign-in failed: {detail}")))
}

async fn exchange_code(http: &reqwest::Client, client: &Client, code: &str, redirect_uri: &str, verifier: &str) -> Result<Tokens> {
    token_request(
        http,
        client,
        vec![
            ("grant_type", "authorization_code"),
            ("code", code),
            ("redirect_uri", redirect_uri),
            ("code_verifier", verifier),
        ],
    )
    .await
}

pub async fn refresh(http: &reqwest::Client, client: &Client, refresh_token: &str) -> Result<Tokens> {
    token_request(http, client, vec![("grant_type", "refresh_token"), ("refresh_token", refresh_token)]).await
}

pub async fn fetch_email(http: &reqwest::Client, provider: &str, token: &str) -> Result<String> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Profile {
        email: Option<String>,
        mail: Option<String>,
        user_principal_name: Option<String>,
    }
    let url = if provider == PROVIDER_GOOGLE {
        "https://openidconnect.googleapis.com/v1/userinfo"
    } else {
        "https://graph.microsoft.com/v1.0/me?$select=mail,userPrincipalName"
    };
    let resp = http.get(url).bearer_auth(token).send().await?;
    if !resp.status().is_success() {
        return Err(AppError::msg("Signed in, but couldn't read the account's email address."));
    }
    let profile: Profile = resp.json().await?;
    profile
        .email
        .or(profile.mail)
        .or(profile.user_principal_name)
        .ok_or_else(|| AppError::msg("Signed in, but the account has no email address."))
}

/// Best effort. Disconnecting must still succeed locally when offline.
pub async fn revoke_google(http: &reqwest::Client, refresh_token: &str) {
    let result = http
        .post("https://oauth2.googleapis.com/revoke")
        .form(&[("token", refresh_token)])
        .send()
        .await;
    if let Err(e) = result {
        log::warn!("couldn't revoke Google token: {}", e.without_url());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::pending;
    use tokio::sync::oneshot;

    fn mock_client(token_url: &'static str) -> Client {
        Client {
            provider: "google",
            client_id: "cid".into(),
            client_secret: None,
            auth_url: "https://auth.invalid/authorize",
            token_url,
            scopes: "a b",
            redirect_host: "127.0.0.1",
            extra_auth_params: &[("prompt", "consent")],
        }
    }

    #[test]
    fn pkce_challenge_matches_rfc7636_example() {
        assert_eq!(
            challenge_for("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn authorize_url_carries_everything_the_provider_needs() {
        let url = authorize_url(&mock_client("https://t.invalid"), "http://127.0.0.1:1234", "st", "ch").unwrap();
        let q: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(q["client_id"], "cid");
        assert_eq!(q["redirect_uri"], "http://127.0.0.1:1234");
        assert_eq!(q["scope"], "a b");
        assert_eq!(q["state"], "st");
        assert_eq!(q["code_challenge"], "ch");
        assert_eq!(q["code_challenge_method"], "S256");
        assert_eq!(q["prompt"], "consent");
        assert_eq!(q["response_type"], "code");
    }

    #[test]
    fn unconfigured_provider_says_so() {
        let cfg = OAuthConfig::default();
        assert!(client_for(PROVIDER_GOOGLE, &cfg).is_err());
        assert!(client_for(PROVIDER_MICROSOFT, &cfg).is_err());
    }

    #[test]
    fn redirect_hosts_match_what_each_provider_allows() {
        let cfg = OAuthConfig {
            google_client_id: "g".into(),
            google_client_secret: String::new(),
            microsoft_client_id: "m".into(),
        };
        let google = client_for(PROVIDER_GOOGLE, &cfg).unwrap();
        assert_eq!(google.redirect_host, "127.0.0.1");
        assert_eq!(google.client_secret, None);
        assert_eq!(client_for(PROVIDER_MICROSOFT, &cfg).unwrap().redirect_host, "localhost");
    }

    async fn hit(port: u16, path: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).await.unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        out
    }

    #[tokio::test(flavor = "current_thread")]
    async fn listener_ignores_strays_and_a_wrong_state_then_accepts_the_real_redirect() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let waiting = tokio::spawn(async move { await_code(&listener, "good").await });

        assert!(hit(port, "/favicon.ico").await.starts_with("HTTP/1.1 404"));
        assert!(hit(port, "/?code=evil&state=bad").await.starts_with("HTTP/1.1 404"));
        let page = hit(port, "/?code=abc123&state=good").await;
        assert!(page.contains("You're connected"));

        assert_eq!(waiting.await.unwrap().unwrap(), "abc123");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn denying_consent_is_a_cancel_and_provider_errors_are_reported() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let waiting = tokio::spawn(async move { await_code(&listener, "s").await });
        hit(port, "/?error=access_denied&state=s").await;
        assert!(matches!(waiting.await.unwrap(), Err(AppError::Cancelled)));

        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let waiting = tokio::spawn(async move { await_code(&listener, "s").await });
        hit(port, "/?error=server_error&error_description=nope&state=s").await;
        let err = waiting.await.unwrap().unwrap_err();
        assert!(err.to_string().contains("nope"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelling_stops_waiting() {
        let http = reqwest::Client::new();
        let (tx, rx) = oneshot::channel::<()>();
        let client = mock_client("http://127.0.0.1:9/token");
        let task = tokio::spawn(async move {
            sign_in(&http, &client, |_| Ok(()), async move {
                let _ = rx.await;
            })
            .await
        });
        tx.send(()).unwrap();
        assert!(matches!(task.await.unwrap(), Err(AppError::Cancelled)));
    }

    /// Plays the browser and the provider's token endpoint end to end.
    #[tokio::test(flavor = "current_thread")]
    async fn full_flow_sends_the_pkce_verifier_and_returns_tokens() {
        let token_server = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let token_port = token_server.local_addr().unwrap().port();
        let token_url: &'static str = Box::leak(format!("http://127.0.0.1:{token_port}/token").into_boxed_str());
        let (body_tx, body_rx) = oneshot::channel::<String>();
        tokio::spawn(async move {
            let (mut s, _) = token_server.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let mut len = 0;
            loop {
                len += s.read(&mut buf[len..]).await.unwrap();
                let text = String::from_utf8_lossy(&buf[..len]).to_string();
                if let Some(split) = text.find("\r\n\r\n") {
                    let declared: usize = text
                        .lines()
                        .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length: ").map(|v| v.trim().parse().unwrap()))
                        .unwrap_or(0);
                    if text.len() - split - 4 >= declared {
                        body_tx.send(text[split + 4..].to_string()).unwrap();
                        break;
                    }
                }
            }
            let json = r#"{"access_token":"at","refresh_token":"rt","expires_in":3600}"#;
            let reply = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}", json.len());
            s.write_all(reply.as_bytes()).await.unwrap();
        });

        let http = reqwest::Client::new();
        let client = mock_client(token_url);
        let (url_tx, url_rx) = oneshot::channel::<String>();
        let browser = tokio::spawn(async move {
            let opened = Url::parse(&url_rx.await.unwrap()).unwrap();
            let q: std::collections::HashMap<_, _> = opened.query_pairs().into_owned().collect();
            let port = Url::parse(&q["redirect_uri"]).unwrap().port().unwrap();
            hit(port, &format!("/?code=the-code&state={}", q["state"])).await;
            q["code_challenge"].clone()
        });

        let tokens = sign_in(
            &http,
            &client,
            move |u| {
                url_tx.send(u.to_string()).unwrap();
                Ok(())
            },
            pending(),
        )
        .await
        .unwrap();
        assert_eq!(tokens.access_token, "at");
        assert_eq!(tokens.refresh_token.as_deref(), Some("rt"));

        let form = body_rx.await.unwrap();
        let sent: std::collections::HashMap<_, _> = url::form_urlencoded::parse(form.as_bytes()).into_owned().collect();
        assert_eq!(sent["code"], "the-code");
        assert_eq!(sent["grant_type"], "authorization_code");
        assert_eq!(challenge_for(&sent["code_verifier"]), browser.await.unwrap());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_revoked_refresh_token_means_reconnect() {
        let server = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = server.local_addr().unwrap().port();
        let token_url: &'static str = Box::leak(format!("http://127.0.0.1:{port}/token").into_boxed_str());
        tokio::spawn(async move {
            let (mut s, _) = server.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = s.read(&mut buf).await;
            let json = r#"{"error":"invalid_grant","error_description":"revoked"}"#;
            let reply = format!("HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}", json.len());
            s.write_all(reply.as_bytes()).await.unwrap();
        });
        let err = refresh(&reqwest::Client::new(), &mock_client(token_url), "rt").await.unwrap_err();
        assert!(matches!(err, AppError::NeedsAuth(_)));
    }
}
