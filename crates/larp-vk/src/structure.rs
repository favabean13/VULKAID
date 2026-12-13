//! Ray-tracing acceleration structures from D3D12 build descriptions, for ray queries.
//!
//! D3D12 names a structure by its card address inside a buffer in the
//! `RAYTRACING_ACCELERATION_STRUCTURE` state; Vulkan wants an object made over that range of the
//! buffer ([`Structure`]), whose address is the same (`buffer address + offset`). The caller
//! keeps the objects (`larp-gpu`'s record of each structure already holds its level, its size
//! and its buffer). Everything else carries over as it is: the bits of the build, geometry and
//! instance flags are D3D12's, and an instance description
//! (`D3D12_RAYTRACING_INSTANCE_DESC`) is laid out as `VkAccelerationStructureInstanceKHR`,
//! a bottom level named by its address in both.

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};
use crate::format;
use crate::list::List;
use crate::memory::Buffer;
use crate::root::SHIFT_SRV;

/// D3D12's `PERFORM_UPDATE` build flag (the others are Vulkan's bits).
const PERFORM_UPDATE: u32 = 0x20;

/// A structure's level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Top,
    Bottom,
}

impl Level {
    fn raw(self) -> vk::AccelerationStructureTypeKHR {
        match self {
            Level::Top => vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            Level::Bottom => vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        }
    }
}

/// A structure: `size` bytes at `offset` (a multiple of 256) in a buffer.
pub struct Structure {
    device: Arc<Device>,
    pub raw: vk::AccelerationStructureKHR,
    /// The structure's card address, the name D3D12 gives it.
    pub address: u64,
    pub level: Level,
    pub size: u64,
}

impl Structure {
    pub fn new(buffer: &Buffer, offset: u64, size: u64, level: Level) -> Result<Self> {
        let device = &buffer.device;
        let accel = structures(device)?;
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.raw)
            .offset(offset)
            .size(size)
            .ty(level.raw());
        let raw = unsafe { accel.create_acceleration_structure(&info, None) }
            .map_err(vk_err("vkCreateAccelerationStructureKHR"))?;
        let address = unsafe {
            accel.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(raw),
            )
        };
        Ok(Self {
            device: device.clone(),
            raw,
            address,
            level,
            size,
        })
    }
}

impl Drop for Structure {
    fn drop(&mut self) {
        if let Some(a) = &self.device.accel {
            unsafe { a.destroy_acceleration_structure(self.raw, None) };
        }
    }
}

fn structures(device: &Device) -> Result<&ash::khr::acceleration_structure::Device> {
    device
        .accel
        .as_ref()
        .ok_or_else(|| Error::Other("the device has no ray-tracing structures".into()))
}

/// `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC` with its geometry flags.
#[derive(Debug, Clone, Copy, Default)]
pub struct Triangles {
    /// `D3D12_RAYTRACING_GEOMETRY_FLAGS`.
    pub flags: u32,
    /// The address of a 3x4 row-major transform, or 0.
    pub transform: u64,
    /// `DXGI_FORMAT_R16_UINT` (57), `R32_UINT` (42), or 0 for none.
    pub index_format: u32,
    /// A DXGI vertex format (`R32G32B32_FLOAT` and the others D3D12 takes).
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub indices: u64,
    pub vertices: u64,
    pub vertex_stride: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_AABBS_DESC` with its geometry flags.
#[derive(Debug, Clone, Copy, Default)]
pub struct Aabbs {
    pub flags: u32,
    pub count: u64,
    pub address: u64,
    pub stride: u64,
}

#[derive(Debug, Clone, Copy)]
pub enum Geometry {
    Triangles(Triangles),
    Aabbs(Aabbs),
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.
#[derive(Debug, Clone, Copy)]
pub enum BuildInputs<'a> {
    Bottom {
        /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
        flags: u32,
        geometries: &'a [Geometry],
    },
    Top {
        flags: u32,
        /// The address of the instance descriptions, or of pointers to them (`pointers`:
        /// `D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS`).
        instances: u64,
        count: u32,
        pointers: bool,
    },
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrebuildInfo {
    pub result: u64,
    pub scratch: u64,
    pub update_scratch: u64,
}

/// A build's Vulkan description, kept together while it is used.
struct Described {
    geometries: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
    level: Level,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    update: bool,
}

impl Described {
    fn info(&self) -> vk::AccelerationStructureBuildGeometryInfoKHR<'_> {
        vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(self.level.raw())
            .flags(self.flags)
            .mode(if self.update {
                vk::BuildAccelerationStructureModeKHR::UPDATE
            } else {
                vk::BuildAccelerationStructureModeKHR::BUILD
            })
            .geometries(&self.geometries)
    }

    fn counts(&self) -> Vec<u32> {
        self.ranges.iter().map(|r| r.primitive_count).collect()
    }
}

fn address(a: u64) -> vk::DeviceOrHostAddressConstKHR {
    vk::DeviceOrHostAddressConstKHR { device_address: a }
}

fn describe(inputs: &BuildInputs<'_>) -> Result<Described> {
    let (flags, level) = match *inputs {
        BuildInputs::Bottom { flags, .. } => (flags, Level::Bottom),
        BuildInputs::Top { flags, .. } => (flags, Level::Top),
    };
    let mut geometries = Vec::new();
    let mut ranges = Vec::new();
    let range = |count: u32| vk::AccelerationStructureBuildRangeInfoKHR {
        primitive_count: count,
        ..Default::default()
    };
    match *inputs {
        BuildInputs::Bottom { geometries: g, .. } => {
            for g in g {
                match *g {
                    Geometry::Triangles(t) => {
                        let vertex_format = format::resource(t.vertex_format).ok_or_else(|| {
                            Error::Other(format!("vertex format {}", t.vertex_format))
                        })?;
                        let (index_type, count) = match t.index_format {
                            0 => (vk::IndexType::NONE_KHR, t.vertex_count / 3),
                            57 => (vk::IndexType::UINT16, t.index_count / 3),
                            42 => (vk::IndexType::UINT32, t.index_count / 3),
                            f => return Err(Error::Other(format!("index format {f}"))),
                        };
                        let triangles =
                            vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                                .vertex_format(vertex_format)
                                .vertex_data(address(t.vertices))
                                .vertex_stride(t.vertex_stride)
                                .max_vertex(t.vertex_count.saturating_sub(1))
                                .index_type(index_type)
                                .index_data(address(t.indices))
                                .transform_data(address(t.transform));
                        geometries.push(
                            vk::AccelerationStructureGeometryKHR::default()
                                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                                .flags(vk::GeometryFlagsKHR::from_raw(t.flags & 3)),
                        );
                        ranges.push(range(count));
                    }
                    Geometry::Aabbs(a) => {
                        let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                            .data(address(a.address))
                            .stride(a.stride);
                        geometries.push(
                            vk::AccelerationStructureGeometryKHR::default()
                                .geometry_type(vk::GeometryTypeKHR::AABBS)
                                .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs })
                                .flags(vk::GeometryFlagsKHR::from_raw(a.flags & 3)),
                        );
                        ranges.push(range(a.count as u32));
                    }
                }
            }
        }
        BuildInputs::Top {
            instances,
            count,
            pointers,
            ..
        } => {
            let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(pointers)
                .data(address(instances));
            geometries.push(
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { instances }),
            );
            ranges.push(range(count));
        }
    }
    Ok(Described {
        geometries,
        ranges,
        level,
        flags: vk::BuildAccelerationStructureFlagsKHR::from_raw(flags & 0x1F),
        update: flags & PERFORM_UPDATE != 0,
    })
}

impl Device {
    /// `GetRaytracingAccelerationStructurePrebuildInfo`: the sizes a build of `inputs` takes
    /// (scratch with room to align it as the device needs: D3D12 aligns it to 256 alone).
    pub fn prebuild(&self, inputs: &BuildInputs<'_>) -> Result<PrebuildInfo> {
        let accel = structures(self)?;
        let d = describe(inputs)?;
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            accel.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &d.info(),
                &d.counts(),
                &mut sizes,
            )
        };
        let slack = self.scratch_align.saturating_sub(256);
        Ok(PrebuildInfo {
            result: sizes.acceleration_structure_size.next_multiple_of(256),
            scratch: sizes.build_scratch_size + slack,
            update_scratch: sizes.update_scratch_size + slack,
        })
    }
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyMode {
    Clone,
    Compact,
}

impl List {
    /// `BuildRaytracingAccelerationStructure`: `inputs` into `to`, updating `from` (or `to`
    /// itself) where the flags say so, with scratch at `scratch` (an address, 256-aligned as
    /// D3D12 asks, of [`PrebuildInfo`]'s size); and the compacted size written to `compacted`
    /// (a `COMPACTED_SIZE` postbuild description), if given.
    pub fn build_structure(
        &mut self,
        to: &Structure,
        inputs: &BuildInputs<'_>,
        from: Option<&Structure>,
        scratch: u64,
        compacted: Option<(&Buffer, u64)>,
    ) -> Result<()> {
        self.flush_barriers();
        self.crumb("BuildRaytracingAccelerationStructure");
        let device = self.device.clone();
        let accel = structures(&device)?;
        self.end_pass();
        let d = describe(inputs)?;
        if d.level != to.level {
            return Err(Error::Other(
                "a build into a structure of the other level".into(),
            ));
        }
        let source = if d.update {
            from.map_or(to.raw, |f| f.raw)
        } else {
            vk::AccelerationStructureKHR::null()
        };
        let info = d
            .info()
            .src_acceleration_structure(source)
            .dst_acceleration_structure(to.raw)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.next_multiple_of(device.scratch_align),
            });
        unsafe {
            accel.cmd_build_acceleration_structures(self.raw, &[info], &[d.ranges.as_slice()])
        };
        if let Some((buffer, offset)) = compacted {
            // (D3D12 writes the postbuild information once the build is done)
            self.structure_barrier();
            self.write_compacted_sizes(&[to], buffer, offset)?;
        }
        Ok(())
    }

    /// `CopyRaytracingAccelerationStructure` in `CLONE` or `COMPACT` mode.
    pub fn copy_structure(
        &mut self,
        to: &Structure,
        from: &Structure,
        mode: CopyMode,
    ) -> Result<()> {
        self.flush_barriers();
        self.crumb("CopyRaytracingAccelerationStructure");
        let device = self.device.clone();
        let accel = structures(&device)?;
        self.end_pass();
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(from.raw)
            .dst(to.raw)
            .mode(match mode {
                CopyMode::Clone => vk::CopyAccelerationStructureModeKHR::CLONE,
                CopyMode::Compact => vk::CopyAccelerationStructureModeKHR::COMPACT,
            });
        unsafe { accel.cmd_copy_acceleration_structure(self.raw, &info) };
        Ok(())
    }

    /// `EmitRaytracingAccelerationStructurePostbuildInfo` of `COMPACTED_SIZE`: each structure's
    /// compacted size (built with `ALLOW_COMPACTION`, and ordered before this by a UAV barrier)
    /// as 64 bits, one after another from `offset` of `to`.
    pub fn write_compacted_sizes(
        &mut self,
        of: &[&Structure],
        to: &Buffer,
        offset: u64,
    ) -> Result<()> {
        self.flush_barriers();
        if of.is_empty() {
            return Ok(());
        }
        let device = self.device.clone();
        let accel = structures(&device)?;
        self.end_pass();
        let n = of.len() as u32;
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
            .query_count(n);
        let pool = unsafe { device.raw.create_query_pool(&info, None) }
            .map_err(vk_err("vkCreateQueryPool"))?;
        self.pools.push(pool);
        let raw: Vec<_> = of.iter().map(|s| s.raw).collect();
        unsafe {
            device.raw.cmd_reset_query_pool(self.raw, pool, 0, n);
            accel.cmd_write_acceleration_structures_properties(
                self.raw,
                &raw,
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                pool,
                0,
            );
            device.raw.cmd_copy_query_pool_results(
                self.raw,
                pool,
                0,
                n,
                to.raw,
                offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
        // D3D12 writes these as a build's UAV writes, which a UAV barrier orders; here they are
        // a copy's, made visible to everything after
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            device.raw.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().memory_barriers(&after),
            )
        };
        Ok(())
    }

    /// Structure builds and copies before what reads the structures they wrote.
    fn structure_barrier(&mut self) {
        self.flush_barriers();
        let s = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(s)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(s)
            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().memory_barriers(&barrier),
            )
        };
    }

    /// Root SRVs of structures (`SetComputeRootShaderResourceView` of a structure's address),
    /// each `(root parameter, structure)`, for the bound pipeline.
    pub fn set_root_structures(&mut self, of: &[(u8, &Structure)]) -> Result<()> {
        let pushed: Vec<_> = of
            .iter()
            .map(|&(slot, s)| {
                (
                    SHIFT_SRV + u32::from(slot),
                    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                    crate::root::Pushed::Structure(s.raw, s.address),
                )
            })
            .collect();
        self.push_root(&pushed)
    }
}
