//! Swap chains on a surface of no window (`VK_EXT_headless_surface`): frames cleared into the
//! back buffers, read back and presented, a resize, and the frame latency wait.

mod common;

use std::sync::Arc;
use std::time::Duration;

use larp_vk::{
    Barrier, Buffer, DeviceOptions, Fence, Footprint, HeapKind, ImageView, LatencyMarker, List,
    LowLatency, QueueKind, State, Surface, Swapchain, SwapchainDesc, Texture, ViewUse, vk,
};

#[test]
fn frames_are_cleared_read_and_presented_across_a_resize() {
    let Some(d) = common::device_with(DeviceOptions::headless()) else {
        return;
    };
    assert!(
        d.caps.swapchain,
        "a device made for surfaces has swap chains"
    );
    let surface = Arc::new(Surface::headless(&d).unwrap());
    let mut chain = Swapchain::new(
        &d,
        &surface,
        SwapchainDesc {
            width: 64,
            height: 48,
            format: vk::Format::B8G8R8A8_UNORM,
            buffers: 2,
            tearing: true,
            hdr10: false,
        },
    )
    .unwrap();
    let made = chain.desc();
    eprintln!("made {made:?}");
    assert_eq!((made.width, made.height), (64, 48));
    assert!(made.buffers >= 2);

    let readback = Buffer::committed(&d, HeapKind::Readback, 64 * 64 * 4).unwrap();
    let done = Fence::new(&d, 0).unwrap();
    let mut lists: Vec<List> = Vec::new();
    let mut views: Vec<ImageView> = Vec::new();
    for frame in 1..=5u64 {
        if frame == 4 {
            chain.resize(32, 32, vk::Format::B8G8R8A8_UNORM).unwrap();
            assert_eq!(
                chain.extent(),
                vk::Extent2D {
                    width: 32,
                    height: 32
                }
            );
        }
        let extent = chain.extent();
        let (_, back) = chain.back_buffer().unwrap().expect("fits the surface");
        let format = back.desc().format;
        let rtv = ImageView::whole(back, 0, ViewUse::Target).unwrap();
        let mut list = List::new(&d, QueueKind::Graphics).unwrap();
        list.begin().unwrap();
        let to = |list: &mut List, before, after| {
            list.barrier(&[Barrier::Image {
                image: back,
                before,
                after,
                mips: None,
                layers: None,
            }])
        };
        to(&mut list, State::Present, State::RenderTarget);
        let shade = frame as f32 / 8.0;
        list.clear_target(
            &rtv,
            vk::ClearColorValue {
                float32: [shade, 0.0, 1.0, 1.0],
            },
            &[],
        );
        to(&mut list, State::RenderTarget, State::CopySource);
        // (the readback is written again each frame: after the frame before's copy, which a
        // barrier orders across submissions on the queue)
        let copy = (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        list.memory_barrier(copy, copy);
        list.copy_image_to_buffer(
            &readback,
            Footprint {
                offset: 0,
                row_pitch: extent.width * 4,
                width: extent.width,
                height: extent.height,
                depth: 1,
                slice_height: 0,
            },
            back,
            (0, 0, vk::ImageAspectFlags::COLOR),
            vk::Offset3D::default(),
        )
        .unwrap();
        to(&mut list, State::CopySource, State::Present);
        list.end().unwrap();
        let shown = chain.present(&[list.raw], &[(&done, frame)]).unwrap();
        assert!(shown, "frame {frame} shown");
        assert!(chain.wait_frames(0, Some(Duration::from_secs(30))).unwrap());
        assert!(done.wait(frame, Some(Duration::from_secs(30))).unwrap());
        // SAFETY: the copy is done and nothing else maps the buffer.
        let bytes = unsafe { readback.mapped() }.unwrap();
        let texel = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let red = (shade * 255.0).round() as u32;
        let want = match format {
            vk::Format::B8G8R8A8_UNORM => 0xFF00_0000 | red << 16 | 0xFF,
            _ => 0xFF00_0000 | 0xFF << 16 | red,
        };
        assert_eq!(texel, want, "frame {frame}: {texel:#x}");
        lists.push(list);
        views.push(rtv);
    }
    drop(views);
    drop(chain);

    // HDR10 where the surface has it; SDR else, said in the log.
    let hdr = Swapchain::new(
        &d,
        &surface,
        SwapchainDesc {
            width: 16,
            height: 16,
            format: vk::Format::A2B10G10R10_UNORM_PACK32,
            buffers: 3,
            tearing: false,
            hdr10: true,
        },
    )
    .unwrap();
    eprintln!("HDR10 asked for: made {:?}", hdr.desc());
    hdr.set_hdr_metadata(&larp_vk::Hdr10Metadata {
        red: [35400, 14600],
        green: [8500, 39850],
        blue: [6550, 2300],
        white: [15635, 16450],
        max_mastering_luminance: 1000,
        min_mastering_luminance: 1,
        max_content_light_level: 1000,
        max_frame_average_light_level: 400,
    });
    drop(hdr);
    common::no_validation_errors(&d);
}

/// Reflex's calls on a swap chain: the sleep, the markers and presents carrying their frame's
/// number. Where the device has no `VK_NV_low_latency2` each is nothing, and frames are shown
/// as before.
#[test]
fn low_latency_frames_sleep_mark_and_present() {
    let Some(d) = common::device_with(DeviceOptions::headless()) else {
        return;
    };
    let surface = Arc::new(Surface::headless(&d).unwrap());
    let mut chain = Swapchain::new(
        &d,
        &surface,
        SwapchainDesc {
            width: 32,
            height: 32,
            format: vk::Format::B8G8R8A8_UNORM,
            buffers: 2,
            tearing: false,
            hdr10: false,
        },
    )
    .unwrap();
    let has = d.caps.low_latency;
    eprintln!("low latency: {has}");
    assert_eq!(chain.has_low_latency(), has);
    let mode = LowLatency {
        on: true,
        boost: true,
        minimum_interval_us: 0,
    };
    assert_eq!(chain.set_low_latency(mode).unwrap(), has);
    assert_eq!(chain.low_latency().on, has);
    let done = Fence::new(&d, 0).unwrap();
    let mut lists: Vec<List> = Vec::new();
    // (frame 2 twice: the second present carries no number)
    for (n, frame) in [1u64, 2, 2, 5].into_iter().enumerate() {
        let slept = chain.latency_sleep(Some(Duration::from_secs(5))).unwrap();
        assert_eq!(slept, has);
        chain.latency_marker(frame, LatencyMarker::SimulationStart);
        chain.latency_marker(frame, LatencyMarker::InputSample);
        chain.latency_marker(frame, LatencyMarker::SimulationEnd);
        chain.latency_marker(frame, LatencyMarker::SubmitStart);
        let (_, back) = chain.back_buffer().unwrap().expect("fits the surface");
        let mut list = List::new(&d, QueueKind::Graphics).unwrap();
        list.begin().unwrap();
        list.barrier(&[Barrier::Image {
            image: back,
            before: State::Present,
            after: State::Present,
            mips: None,
            layers: None,
        }]);
        list.end().unwrap();
        chain.latency_marker(frame, LatencyMarker::SubmitEnd);
        chain.latency_marker(frame, LatencyMarker::PresentStart);
        let value = n as u64 + 1;
        assert!(
            chain
                .present_frame(&[list.raw], &[(&done, value)], frame)
                .unwrap()
        );
        chain.latency_marker(frame, LatencyMarker::PresentEnd);
        assert!(done.wait(value, Some(Duration::from_secs(30))).unwrap());
        lists.push(list);
    }
    // The mode outlives a resize.
    chain.resize(16, 16, vk::Format::B8G8R8A8_UNORM).unwrap();
    assert_eq!(chain.low_latency().on, has);
    assert_eq!(chain.set_low_latency(LowLatency::default()).unwrap(), has);
    assert!(!chain.latency_sleep(None).unwrap());
    drop(chain);
    common::no_validation_errors(&d);
}
