#![cfg(target_os = "macos")]
//! A limit on what this process holds, which is its own test binary so that a limit set here is
//! nobody else's.
use mmh3_metal::{Device, ops::Array};
use std::sync::Barrier;

/// An allocation past the limit fails as it would on a device that small, and the memory the
/// process was holding is its own again once it lets go.
#[test]
fn an_allocation_past_the_limit_finds_no_memory() {
    let device = Device::new().unwrap();
    let rows = 64;
    let cols = 64;
    let bytes = rows * cols * 4;

    let held = Array::zeros(&device, rows, cols).unwrap();
    assert_eq!(mmh3_metal::allocated_bytes(), bytes);

    // Room for what is held and nothing more.
    mmh3_metal::set_allocation_limit(bytes);
    let Err(error) = Array::zeros(&device, rows, cols) else {
        panic!("a limit gave away memory it had none of");
    };
    assert!(error.is_out_of_memory(), "{error}");

    drop(held);
    assert_eq!(mmh3_metal::allocated_bytes(), 0);
    Array::zeros(&device, rows, cols).unwrap();

    mmh3_metal::set_allocation_limit(0);

    // Keep this in the same test: the limit and the allocation count belong to the process.
    video_conversion_needs_no_spare_device_memory(&device);
    concurrent_allocations_respect_the_limit(&device);
    large_scratch_accounts_for_its_capacity();
    for drain_between_allocations in [true, false] {
        fixed_budget_reclaims_idle_buffers_before_a_miss(drain_between_allocations);
    }
}

fn fixed_budget_reclaims_idle_buffers_before_a_miss(drain_between_allocations: bool) {
    let device = Device::new().unwrap();
    let cols = 1 << 20;
    mmh3_metal::set_allocation_limit(32 << 20);
    for rows in [8, 8, 6, 8] {
        drop(Array::zeros(&device, rows, cols).unwrap());
        if drain_between_allocations {
            device.synchronize().unwrap();
        }
    }
    device.synchronize().unwrap();
    mmh3_metal::set_allocation_limit(0);
    assert_eq!(device.stats().buffer_reuses, 1);
    assert_eq!(mmh3_metal::allocated_bytes(), 0);
}

fn large_scratch_accounts_for_its_capacity() {
    let device = Device::new().unwrap();
    let cols = 1 << 20;
    let small = 64 * cols * 4;
    let large = 72 * cols * 4;
    drop(Array::zeros(&device, 72, cols).unwrap());
    let before = device.stats();
    let held = Array::zeros(&device, 64, cols).unwrap();
    assert_eq!(device.stats().buffer_reuses, before.buffer_reuses + 1);
    assert_eq!(mmh3_metal::allocated_bytes(), large);
    assert_eq!(held.shape(), [64, cols]);
    drop(held);
    assert_eq!(mmh3_metal::allocated_bytes(), 0);

    mmh3_metal::set_allocation_limit(small);
    let exact = Array::zeros(&device, 64, cols).unwrap();
    assert_eq!(mmh3_metal::allocated_bytes(), small);
    assert_eq!(device.stats().buffer_reuses, before.buffer_reuses + 1);
    drop(exact);
    mmh3_metal::set_allocation_limit(0);
    device.synchronize().unwrap();
    assert_eq!(mmh3_metal::allocated_bytes(), 0);
}

fn concurrent_allocations_respect_the_limit(device: &Device) {
    let budget = 1024 * 1024;
    mmh3_metal::set_allocation_limit(budget);
    let barrier = Barrier::new(16);
    let held = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..16)
            .map(|_| {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    Array::zeros(device, 1, budget / 4)
                })
            })
            .collect();
        jobs.into_iter()
            .map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
    });

    let successful = held.iter().filter(|result| result.is_ok()).count();
    assert_eq!(successful, 1, "only one allocation fits in the budget");
    assert_eq!(mmh3_metal::allocated_bytes(), budget);
    for error in held.iter().filter_map(|result| result.as_ref().err()) {
        assert!(error.is_out_of_memory(), "{error}");
    }
    drop(held);
    assert_eq!(mmh3_metal::allocated_bytes(), 0);
    // Refused allocations must not leave reservations behind.
    Array::zeros(device, 1, budget / 4).unwrap();
    mmh3_metal::set_allocation_limit(0);
}

fn video_conversion_needs_no_spare_device_memory(device: &Device) {
    let pixels = mmh3_core::tensor::Tensor::new(vec![3, 1, 2, 2], vec![0.25; 12]);
    let frames = mmh3_metal::vae::MetalVideoFrames::from_pixels(device, &pixels).unwrap();
    let held = mmh3_metal::allocated_bytes();
    mmh3_metal::set_allocation_limit(held);
    let result = frames.to_yuv420();
    mmh3_metal::set_allocation_limit(0);
    assert_eq!(
        result.unwrap(),
        mmh3_core::media::Yuv420::from_pixels(&pixels).unwrap()
    );
    assert_eq!(mmh3_metal::allocated_bytes(), held);
}
