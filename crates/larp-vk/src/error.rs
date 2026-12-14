use ash::vk;

/// What went wrong on the host.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Vulkan could not be loaded: {0}")]
    Load(String),
    /// No device has what the port needs: each device and what it lacks.
    #[error("no Vulkan device can run the title:{}", .0.iter().map(|(d, why)| format!("\n  {d}: lacks {}", why.join(", "))).collect::<String>())]
    NoDevice(Vec<(String, Vec<String>)>),
    #[error("{what}: {result}")]
    Vk {
        what: &'static str,
        result: vk::Result,
    },
    #[error("{0}")]
    Other(String),
    /// The device was lost earlier: why.
    #[error("the device is lost: {0}")]
    Lost(String),
}

impl Error {
    /// Whether it says the device is lost.
    pub fn is_lost(&self) -> bool {
        match self {
            Error::Vk { result, .. } => *result == vk::Result::ERROR_DEVICE_LOST,
            Error::Lost(_) => true,
            Error::Other(text) => text.contains("DEVICE_LOST"),
            _ => false,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Names a failed Vulkan call: `call.map_err(vk_err("vkCreateBuffer"))`.
pub(crate) fn vk_err(what: &'static str) -> impl Fn(vk::Result) -> Error {
    move |result| Error::Vk { what, result }
}
