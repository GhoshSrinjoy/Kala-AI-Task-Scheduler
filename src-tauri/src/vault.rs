//! Credentials are sealed with a random key that lives only in the OS keychain.
//! Keeping the secrets themselves in SQLite sidesteps per-entry size limits (a
//! Microsoft refresh token can outgrow what Windows Credential Manager accepts).

use crate::error::{AppError, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use chacha20poly1305::{aead::Aead, ChaCha20Poly1305, Key, KeyInit, Nonce};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

const SERVICE: &str = "com.ghoshsrinjoy.kala";
const KEY_ENTRY: &str = "master-key";
const NONCE_LEN: usize = 12;

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Secret {
    Oauth { refresh_token: String },
    Password { password: String },
}

pub struct Vault {
    key: Mutex<Option<[u8; 32]>>,
}

impl Vault {
    pub fn new() -> Self {
        Vault { key: Mutex::new(None) }
    }

    #[cfg(test)]
    pub fn with_key(key: [u8; 32]) -> Self {
        Vault { key: Mutex::new(Some(key)) }
    }

    fn key(&self) -> Result<[u8; 32]> {
        let mut slot = self.key.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = *slot {
            return Ok(k);
        }
        let k = load_or_create_key()?;
        *slot = Some(k);
        Ok(k)
    }

    pub fn seal(&self, secret: &Secret) -> Result<Vec<u8>> {
        let key = self.key()?;
        let plain = serde_json::to_vec(secret).map_err(|e| AppError::msg(e.to_string()))?;
        let mut nonce = [0u8; NONCE_LEN];
        getrandom::fill(&mut nonce).map_err(|e| AppError::msg(e.to_string()))?;
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&key));
        let sealed = cipher
            .encrypt(Nonce::from_slice(&nonce), plain.as_slice())
            .map_err(|_| AppError::msg("Couldn't encrypt credentials."))?;
        let mut out = nonce.to_vec();
        out.extend_from_slice(&sealed);
        Ok(out)
    }

    /// Fails with `NeedsAuth` if the keychain entry was reset, so the account
    /// asks to reconnect instead of breaking the app.
    pub fn open(&self, blob: &[u8]) -> Result<Secret> {
        let lost = || AppError::NeedsAuth("Saved credentials can no longer be read. Reconnect this account.".into());
        if blob.len() <= NONCE_LEN {
            return Err(lost());
        }
        let key = self.key()?;
        let (nonce, sealed) = blob.split_at(NONCE_LEN);
        let cipher = ChaCha20Poly1305::new(Key::from_slice(&key));
        let plain = cipher.decrypt(Nonce::from_slice(nonce), sealed).map_err(|_| lost())?;
        serde_json::from_slice(&plain).map_err(|_| lost())
    }
}

impl Default for Vault {
    fn default() -> Self {
        Self::new()
    }
}

fn load_or_create_key() -> Result<[u8; 32]> {
    let unavailable = |e: keyring::Error| {
        AppError::msg(format!(
            "Your system keychain isn't available, so credentials can't be stored safely ({e}). \
             On Linux, make sure a Secret Service provider such as GNOME Keyring is running."
        ))
    };
    let entry = keyring::Entry::new(SERVICE, KEY_ENTRY).map_err(unavailable)?;
    match entry.get_password() {
        Ok(encoded) => {
            if let Some(key) = STANDARD.decode(encoded.trim()).ok().and_then(|b| <[u8; 32]>::try_from(b).ok()) {
                return Ok(key);
            }
            log::warn!("keychain entry is malformed; generating a new key");
        }
        Err(keyring::Error::NoEntry) => {}
        Err(e) => return Err(unavailable(e)),
    }
    let mut key = [0u8; 32];
    getrandom::fill(&mut key).map_err(|e| AppError::msg(e.to_string()))?;
    entry.set_password(&STANDARD.encode(key)).map_err(unavailable)?;
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_uses_a_fresh_nonce() {
        let vault = Vault::with_key([7; 32]);
        let secret = Secret::Password { password: "hunter2".into() };
        let a = vault.seal(&secret).unwrap();
        let b = vault.seal(&secret).unwrap();
        assert_ne!(a, b);
        assert_eq!(vault.open(&a).unwrap(), secret);
    }

    #[test]
    fn plaintext_is_not_in_the_blob() {
        let vault = Vault::with_key([7; 32]);
        let blob = vault.seal(&Secret::Password { password: "hunter2".into() }).unwrap();
        assert!(!blob.windows(7).any(|w| w == b"hunter2"));
    }

    #[test]
    fn wrong_key_or_tampering_asks_to_reconnect() {
        let blob = Vault::with_key([7; 32]).seal(&Secret::Oauth { refresh_token: "t".into() }).unwrap();
        assert!(matches!(Vault::with_key([8; 32]).open(&blob), Err(AppError::NeedsAuth(_))));

        let mut tampered = blob.clone();
        *tampered.last_mut().unwrap() ^= 1;
        assert!(matches!(Vault::with_key([7; 32]).open(&tampered), Err(AppError::NeedsAuth(_))));
        assert!(matches!(Vault::with_key([7; 32]).open(&[1, 2, 3]), Err(AppError::NeedsAuth(_))));
    }
}
