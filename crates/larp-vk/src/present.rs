//! A presenter: DXGI's flip-model swap chain on Vulkan's, for a lane's presents.
//!
//! Its buffers are textures of the caller's (as vkd3d-proton's are): lists draw into them as
//! into any, and [`Presenter::present`] copies the current one into the image the Vulkan swap
//! chain gives (scaled and converted where the window's size or the surface's format differ),
//! once the lane's work before it has run. So a buffer lives as long as its holder keeps it,
//! and the Vulkan swap chain may be made again (resized, put in HDR, its present mode changed)
//! under it.
//!
//! Reflex's calls go to the latest presenter made ([`reflex`]).

use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk;

use crate::device::QueueKind;
use crate::error::{Error, Result};
use crate::fence::Fence;
use crate::lanes::Lane;
use crate::list::{Barrier, List, State};
use crate::memory::HeapKind;
use crate::resource::{
    ALLOW_RENDER_TARGET, ALLOW_UNORDERED_ACCESS, DIMENSION_2D, Place, Resource, ResourceDesc,
};
use crate::swapchain::{Hdr10Metadata, Surface, Swapchain, SwapchainDesc};

/// What a presenter is asked to be (`DXGI_SWAP_CHAIN_DESC1`'s part that matters here).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresenterDesc {
    /// 0 for the window's.
    pub width: u32,
    pub height: u32,
    /// A DXGI format: `R8G8B8A8_UNORM` (or `_SRGB`), `B8G8R8A8_UNORM` (or `_SRGB`),
    /// `R10G10B10A2_UNORM` or `R16G16B16A16_FLOAT`.
    pub format: u32,
    pub buffers: u32,
    /// Buffers shaders may write (`DXGI_USAGE_UNORDERED_ACCESS`).
    pub unordered_access: bool,
}

pub struct Presenter {
    lane: Arc<Lane>,
    chain: Mutex<Chain>,
}

struct Chain {
    desc: PresenterDesc,
    vk: Swapchain,
    /// The buffers, presented in turn.
    buffers: Vec<Arc<Resource>>,
    /// Presents made (the current buffer is the count's remainder).
    presents: u64,
    /// The copy into the Vulkan swap chain's image: a list per present in the air, with the
    /// value of `done` its present signals.
    lists: Vec<(List, u64)>,
    done: Fence,
    /// The Vulkan swap chain no longer fits the window: made again before the next present.
    stale: bool,
}

/// The Vulkan format a swap chain of DXGI format `f` is (flip model's four).
pub fn chain_format(f: u32) -> Result<vk::Format> {
    Ok(match f {
        28 | 29 => vk::Format::R8G8B8A8_UNORM,
        87 | 91 => vk::Format::B8G8R8A8_UNORM,
        24 => vk::Format::A2B10G10R10_UNORM_PACK32,
        10 => vk::Format::R16G16B16A16_SFLOAT,
        other => return Err(Error::Other(format!("a swap chain of DXGI format {other}"))),
    })
}

/// The buffers: render targets of the presenter's size and format.
fn make_buffers(lane: &Lane, desc: &PresenterDesc) -> Result<Vec<Arc<Resource>>> {
    let mut flags = ALLOW_RENDER_TARGET;
    if desc.unordered_access {
        flags |= ALLOW_UNORDERED_ACCESS;
    }
    let texture = ResourceDesc {
        dimension: DIMENSION_2D,
        width: u64::from(desc.width),
        height: desc.height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: desc.format,
        sample_count: 1,
        flags,
        ..Default::default()
    };
    let device = lane.lanes().device();
    (0..desc.buffers.max(1))
        .map(|i| {
            let r = Resource::made(device, &texture, Place::Committed(HeapKind::Default))?;
            r.set_name(&format!("swap chain buffer {i}"));
            Ok(r)
        })
        .collect()
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Presenter {
    /// A presenter of `lane`'s work to `surface`; Reflex's calls go to it from here on.
    pub fn new(
        lane: &Arc<Lane>,
        surface: &Arc<Surface>,
        mut desc: PresenterDesc,
    ) -> Result<Arc<Self>> {
        let lanes = lane.lanes();
        lanes.alive()?;
        let device = lanes.device();
        let vk_chain = lanes.check(Swapchain::new(
            device,
            surface,
            SwapchainDesc {
                width: desc.width.max(1),
                height: desc.height.max(1),
                format: chain_format(desc.format)?,
                buffers: desc.buffers.max(2),
                tearing: false,
                hdr10: false,
            },
        ))?;
        if desc.width == 0 || desc.height == 0 {
            let made = vk_chain.desc();
            desc.width = made.width.max(1);
            desc.height = made.height.max(1);
        }
        let chain = Chain {
            buffers: lanes.check(make_buffers(lane, &desc))?,
            desc,
            vk: vk_chain,
            presents: 0,
            lists: Vec::new(),
            done: lanes.check(Fence::new(device, 0))?,
            stale: false,
        };
        let made = Arc::new(Self {
            lane: lane.clone(),
            chain: Mutex::new(chain),
        });
        reflex::made(&made);
        Ok(made)
    }

    fn chain(&self) -> MutexGuard<'_, Chain> {
        lock(&self.chain)
    }

    pub fn lane(&self) -> &Arc<Lane> {
        &self.lane
    }

    pub fn desc(&self) -> PresenterDesc {
        self.chain().desc
    }

    /// `GetCurrentBackBufferIndex`.
    pub fn current(&self) -> u32 {
        let c = self.chain();
        (c.presents % c.buffers.len() as u64) as u32
    }

    /// `GetBuffer`.
    pub fn buffer(&self, index: u32) -> Option<Arc<Resource>> {
        self.chain().buffers.get(index as usize).cloned()
    }

    /// The current buffer (the one the next present shows).
    pub fn back(&self) -> Arc<Resource> {
        let c = self.chain();
        c.buffers[(c.presents % c.buffers.len() as u64) as usize].clone()
    }

    /// `Present`: the current buffer shown, once the lane's work submitted before has run.
    /// Interval 0 does not wait for the screen (tearing where allowed); 1 and up do. Whether
    /// anything was shown: not while the window is minimized.
    pub fn present(&self, interval: u32) -> Result<bool> {
        let lanes = self.lane.lanes();
        lanes.alive()?;
        lanes.check(self.present_now(interval))
    }

    fn present_now(&self, interval: u32) -> Result<bool> {
        let device = self.lane.lanes().device();
        // What was submitted before the present (and the `Wait`s put after).
        let drawn = self.lane.flushed()?;
        let mut c = self.chain();
        let c = &mut *c;
        c.vk.set_tearing(interval == 0)?;
        if c.stale {
            c.refit()?;
        }
        let index = (c.presents % c.buffers.len() as u64) as usize;
        let from = c.buffers[index].clone();
        let from = from
            .texture()
            .ok_or_else(|| Error::Other("a swap chain buffer that is no texture".into()))?;

        // A list whose last present has run.
        let completed = c.done.completed()?;
        let slot = match c.lists.iter().position(|(_, v)| *v <= completed) {
            Some(i) => i,
            None => {
                c.lists.push((List::new(device, QueueKind::Graphics)?, 0));
                c.lists.len() - 1
            }
        };
        let mut tries = 0;
        let shown = loop {
            let image = match c.vk.back_buffer()? {
                Some((_, image)) => image,
                None if tries == 0 => {
                    tries += 1;
                    c.refit()?;
                    continue;
                }
                // The window is minimized or gone: nothing shown, as DXGI's occluded present.
                None => break None,
            };
            let list = &mut c.lists[slot].0;
            list.begin()?;
            list.barrier(&[
                Barrier::Image {
                    image,
                    before: State::Undefined,
                    after: State::CopyDest,
                    mips: None,
                    layers: None,
                },
                Barrier::Image {
                    image: from,
                    before: State::Common,
                    after: State::CopySource,
                    mips: None,
                    layers: None,
                },
            ]);
            list.blit(image, from);
            list.barrier(&[Barrier::Image {
                image,
                before: State::CopyDest,
                after: State::Present,
                mips: None,
                layers: None,
            }]);
            list.end()?;
            break Some(list.raw);
        };
        c.presents += 1;
        let Some(raw) = shown else { return Ok(false) };
        let value = c.presents;
        c.lists[slot].1 = value;
        let fits = c.vk.present_after(
            &[raw],
            &[(&self.lane.timeline, drawn)],
            &[(&c.done, value)],
            reflex::presenting(),
        )?;
        c.stale = !fits;
        Ok(true)
    }

    /// `ResizeBuffers`: the buffers made again (a count or format of 0 kept, a size of 0 the
    /// window's), and the Vulkan swap chain for the window. No buffer may be in use.
    pub fn resize(
        &self,
        count: u32,
        width: u32,
        height: u32,
        format: u32,
        unordered_access: Option<bool>,
    ) -> Result<()> {
        let lanes = self.lane.lanes();
        let mut c = self.chain();
        let mut desc = c.desc;
        if count != 0 {
            desc.buffers = count;
        }
        if format != 0 {
            chain_format(format)?;
            desc.format = format;
        }
        if let Some(uav) = unordered_access {
            desc.unordered_access = uav;
        }
        // The copies of the old buffers have run before they go.
        lanes.check(c.done.wait(c.presents, None))?;
        c.buffers.clear();
        if width != 0 && height != 0 {
            (desc.width, desc.height) = (width, height);
        }
        c.desc = desc;
        lanes.check(c.refit())?;
        let made = c.vk.desc();
        c.desc.width = if width == 0 { made.width.max(1) } else { width };
        c.desc.height = if height == 0 {
            made.height.max(1)
        } else {
            height
        };
        c.buffers = lanes.check(make_buffers(&self.lane, &c.desc))?;
        c.presents = 0;
        for l in &mut c.lists {
            l.1 = 0;
        }
        c.done = lanes.check(Fence::new(lanes.device(), 0))?;
        Ok(())
    }

    /// `SetColorSpace1`: HDR10 (ST 2084 over BT.2020) or not; other color spaces show as sRGB.
    pub fn set_hdr10(&self, on: bool) -> Result<()> {
        self.chain().vk.set_hdr10(on)
    }

    /// `SetHDRMetaData` of HDR10's mastering display.
    pub fn set_hdr_metadata(&self, m: &Hdr10Metadata) {
        self.chain().vk.set_hdr_metadata(m);
    }
}

impl Chain {
    /// Makes the Vulkan swap chain again for the window as it is now (its size is the surface's
    /// where the system gives one, as on Windows).
    fn refit(&mut self) -> Result<()> {
        let format = chain_format(self.desc.format)?;
        self.vk.resize(self.desc.width, self.desc.height, format)?;
        self.stale = false;
        Ok(())
    }
}

/// Reflex: what `NvAPI_D3D_SetSleepMode`, `NvAPI_D3D_Sleep` and `NvAPI_D3D_SetLatencyMarker` do
/// with a D3D12 device, done with `VK_NV_low_latency2` on the presenter's swap chain (Vulkan's
/// low latency mode is the swap chain's): the latest made, which takes the mode given before
/// it. A present carries the frame of the last `PresentStart` marker. Each answers false where
/// the device has no low latency mode, as NVAPI where its driver has none.
pub mod reflex {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, Weak};
    use std::time::Duration;

    use super::{Presenter, lock};
    use crate::device::Device;
    use crate::latency::{LatencyMarker, LowLatency};

    struct State {
        mode: LowLatency,
        chain: Weak<Presenter>,
    }

    static STATE: Mutex<State> = Mutex::new(State {
        mode: LowLatency {
            on: false,
            boost: false,
            minimum_interval_us: 0,
        },
        chain: Weak::new(),
    });
    /// The frame the next present carries (the last `PresentStart` marker's; 0 for none).
    static PRESENTING: AtomicU64 = AtomicU64::new(0);

    /// The presenter the calls go to.
    fn chain() -> Option<Arc<Presenter>> {
        lock(&STATE).chain.upgrade()
    }

    /// A presenter was made: it takes the mode, and the calls from here on.
    pub(super) fn made(p: &Arc<Presenter>) {
        let mode = {
            let mut s = lock(&STATE);
            s.chain = Arc::downgrade(p);
            s.mode
        };
        if mode != LowLatency::default()
            && let Err(e) = p.chain().vk.set_low_latency(mode)
        {
            tracing::warn!(error = %e, "low latency mode: not given to the new swap chain");
        }
    }

    /// The frame a present carries, taken.
    pub(super) fn presenting() -> u64 {
        PRESENTING.swap(0, Relaxed)
    }

    /// `NvAPI_D3D_SetSleepMode`: whether `device` has the mode (given to the presenter now, or
    /// to the next one made).
    pub fn set_sleep_mode(device: &Device, mode: LowLatency) -> bool {
        if !device.caps.low_latency {
            return false;
        }
        lock(&STATE).mode = mode;
        match chain() {
            Some(p) => p.chain().vk.set_low_latency(mode).unwrap_or_else(|e| {
                tracing::warn!(error = %e, "low latency mode: refused");
                false
            }),
            None => true,
        }
    }

    /// `NvAPI_D3D_Sleep`: waits as long as the driver says (at most a second) before a frame
    /// begins; the presenter is free meanwhile. Whether it slept.
    pub fn sleep() -> bool {
        let Some(p) = chain() else { return false };
        let begun = p.chain().vk.latency_sleep_begin();
        match begun {
            Ok(Some((fence, value))) => fence
                .wait(value, Some(Duration::from_secs(1)))
                .unwrap_or(false),
            Ok(None) => false,
            Err(e) => {
                tracing::warn!(error = %e, "low latency sleep: refused");
                false
            }
        }
    }

    /// `NvAPI_D3D_SetLatencyMarker`. A `PresentStart` also numbers the next present.
    pub fn marker(frame: u64, marker: LatencyMarker) -> bool {
        let Some(p) = chain() else { return false };
        let c = p.chain();
        if !c.vk.has_low_latency() {
            return false;
        }
        c.vk.latency_marker(frame, marker);
        if marker == LatencyMarker::PresentStart {
            PRESENTING.store(frame, Relaxed);
        }
        true
    }
}
