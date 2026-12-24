use serde::{ser::SerializeStruct, Serialize, Serializer};

pub type Result<T> = std::result::Result<T, AppError>;

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("{0}")]
    Message(String),
    /// Credentials were rejected. Retrying won't help; the user must reconnect.
    #[error("{0}")]
    NeedsAuth(String),
    #[error("Can't reach the server. Check your connection and try again.")]
    Offline,
    #[error("This event changed on the server. It has been refreshed, so please try again.")]
    Conflict,
    #[error("That item no longer exists.")]
    NotFound,
    #[error("Sign-in was cancelled.")]
    Cancelled,
    #[error("Database error: {0}")]
    Db(#[from] rusqlite::Error),
}

impl AppError {
    pub fn msg(s: impl Into<String>) -> Self {
        AppError::Message(s.into())
    }

    fn kind(&self) -> &'static str {
        match self {
            AppError::Message(_) => "error",
            AppError::NeedsAuth(_) => "needs_auth",
            AppError::Offline => "offline",
            AppError::Conflict => "conflict",
            AppError::NotFound => "not_found",
            AppError::Cancelled => "cancelled",
            AppError::Db(_) => "db",
        }
    }
}

impl From<reqwest::Error> for AppError {
    fn from(e: reqwest::Error) -> Self {
        if e.is_connect() || e.is_timeout() {
            AppError::Offline
        } else {
            // Dropping the URL keeps query strings out of logs and error text.
            AppError::Message(e.without_url().to_string())
        }
    }
}

impl From<url::ParseError> for AppError {
    fn from(_: url::ParseError) -> Self {
        AppError::msg("That doesn't look like a valid address.")
    }
}

impl From<tauri::Error> for AppError {
    fn from(e: tauri::Error) -> Self {
        AppError::Message(e.to_string())
    }
}

impl Serialize for AppError {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        let mut st = s.serialize_struct("AppError", 2)?;
        st.serialize_field("kind", self.kind())?;
        st.serialize_field("message", &self.to_string())?;
        st.end()
    }
}
