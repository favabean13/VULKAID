//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are pools of this module's (`larp_vk::TextureHeaps`,
//! which does what D3D12 Memory Allocator's pools did for this module on D3D12):
//! heaps of [`BLOCK`] bytes, small textures apart from the others, and a
//! piece taken back when the host texture placed in it goes.
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture of 128 KiB or less (`larp_vk::SMALL_MOST`) is placed at the
//! alignment the driver asks, in heaps of their own: the title streams tens
//! of thousands of textures smaller than 64 KiB, and their coming and going
//! then leaves the larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::sync::OnceLock;

/// The size of a heap of the pools': textures of up to this are cut from
/// such heaps.
pub(crate) const BLOCK: u64 = 64 << 20;

/// The pools, made with the first texture.
static HEAPS: OnceLock<larp_vk::TextureHeaps> = OnceLock::new();

/// A host texture of `desc`, placed in a piece of a heap of the pools (module comment: whether
/// one may be made for it). `None`, said once, if the host refuses it.
#[track_caller]
pub(crate) fn texture(host: &crate::host::Host, desc: &larp_vk::ResourceDesc) -> Option<crate::res::Res> {
    let device = host.device.vk();
    let heaps = HEAPS.get_or_init(|| {
        tracing::info!(
            "placed textures: host textures cut from pooled heaps of {} MB, a heap made while the card's budget allows",
            BLOCK >> 20
        );
        larp_vk::TextureHeaps::new(device, BLOCK)
    });
    let grow = crate::cardmem::may_grow(BLOCK);
    let done = std::cell::Cell::new(None);
    let made = larp_vk::Resource::made(device, desc, larp_vk::Place::Pooled(heaps, grow, &done));
    let (texture, placed) = match made.map(|t| (t, done.get())) {
        Ok((t, Some(placed))) => (t, placed),
        Ok((_, None)) => return None,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::error!(
                    error = %e,
                    "placed textures: a host texture could not be placed in a heap: none is made (said once)"
                );
            });
            return None;
        }
    };
    match placed.how {
        larp_vk::How::PastTarget => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        larp_vk::How::OwnHeap => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        larp_vk::How::InHeap => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if placed.small {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
    }
    crate::made::at("texture placed in a heap", placed.bytes);
    Some(texture)
}

/// The bytes of the heaps on the card and, of them, those in pieces taken;
/// `None` before the first texture. A piece given back is free space of its
/// heap, for the next texture: the heap itself goes back to the system only
/// when it is empty, so letting textures go lowers the second figure and,
/// as a rule, not the card's memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let b = HEAPS.get()?.bytes();
    Some([b.all, b.taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// heaps (the rest are heaps of one texture); `None` before the first
/// texture.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let b = HEAPS.get()?.bytes();
    Some([b.blocks, b.block_bytes, b.all])
}
