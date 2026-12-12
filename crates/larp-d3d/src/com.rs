//! The objects, named as the `windows` crate names D3D12's and DXGI's interfaces: each a counted
//! reference ([`Shared`], an `Arc` held by its object's address) to this crate's object, so
//! cloning one is `AddRef` and dropping it `Release`. Every version of an interface is the one type (`ID3D12Device10` is
//! `ID3D12Device`), as this crate's objects have every version's methods, so `cast` between
//! versions always succeeds.

#![allow(non_camel_case_types, clippy::upper_case_acronyms)]

use std::ffi::c_void;
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::own::*;

/// A counted reference to a `T` of an `Arc`, held as the `T`'s address (`Arc::into_raw`'s), as a
/// COM pointer is: an interface's bits are its `as_raw`, so a structure the caller fills with
/// either (`pResource` copied from an interface or set to its `as_raw`) names the object alike.
/// An `Arc` itself points at its counts, 16 bytes before: read as one, an `as_raw` named garbage
/// (a texture barrier's image of no format and 3,003,241,936 layers, which NVIDIA's driver
/// crashed on).
#[repr(transparent)]
pub struct Shared<T>(std::ptr::NonNull<T>);

// SAFETY: an `Arc<T>`'s, which these are.
unsafe impl<T: Send + Sync> Send for Shared<T> {}
// SAFETY: an `Arc<T>`'s, which these are.
unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub fn new(arc: Arc<T>) -> Self {
        // SAFETY: `into_raw` is never null.
        Self(unsafe { std::ptr::NonNull::new_unchecked(Arc::into_raw(arc).cast_mut()) })
    }

    /// Another `Arc` of the object.
    pub fn arc(&self) -> Arc<T> {
        // SAFETY: the object is an `Arc`'s, alive while `self` is.
        unsafe {
            Arc::increment_strong_count(self.0.as_ptr());
            Arc::from_raw(self.0.as_ptr())
        }
    }

    /// The `Arc` this is, lent (where an `&Arc<T>` is asked for).
    pub(crate) fn lent(&self) -> std::mem::ManuallyDrop<Arc<T>> {
        // SAFETY: as `arc`, without a count taken (and none given back: not dropped).
        std::mem::ManuallyDrop::new(unsafe { Arc::from_raw(self.0.as_ptr()) })
    }

    pub fn as_ptr(this: &Self) -> *const T {
        this.0.as_ptr()
    }

    pub fn strong_count(this: &Self) -> usize {
        Arc::strong_count(&this.lent())
    }

    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        a.0 == b.0
    }

    pub fn downgrade(this: &Self) -> std::sync::Weak<T> {
        Arc::downgrade(&this.lent())
    }

    /// The reference `raw` (an `into_raw`, or an `as_raw` with a count given up) holds.
    ///
    /// # Safety
    /// As `Arc::from_raw`.
    pub unsafe fn from_raw(raw: *const T) -> Self {
        // SAFETY: the caller's.
        Self(unsafe { std::ptr::NonNull::new_unchecked(raw.cast_mut()) })
    }

    pub fn into_raw(this: Self) -> *const T {
        let raw = this.0.as_ptr();
        std::mem::forget(this);
        raw
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        // SAFETY: the object is an `Arc`'s, alive.
        unsafe { Arc::increment_strong_count(self.0.as_ptr()) };
        Self(self.0)
    }
}

impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        // SAFETY: this reference's count, given back once.
        unsafe { Arc::decrement_strong_count(self.0.as_ptr()) };
    }
}

impl<T> std::ops::Deref for Shared<T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: alive while `self` is.
        unsafe { self.0.as_ref() }
    }
}

impl<T: Default> Default for Shared<T> {
    fn default() -> Self {
        Self::new(Arc::default())
    }
}

impl<T> From<Arc<T>> for Shared<T> {
    fn from(arc: Arc<T>) -> Self {
        Self::new(arc)
    }
}

/// What `windows::core::Interface` gives the objects this crate's users call: `cast` to
/// another interface of the same object, and the object's address (`as_raw`), which names it
/// as long as it lives.
pub trait Interface: Clone + Sized {
    /// The interface's id, where something asks for it by id (`CheckInterfaceSupport`).
    const IID: GUID;
    #[doc(hidden)]
    fn object(&self) -> Object;
    #[doc(hidden)]
    fn from_object(object: Object) -> Option<Self>;
    /// The object as interface `T`: `E_NOINTERFACE` where it is no `T`.
    fn cast<T: Interface>(&self) -> Result<T> {
        T::from_object(self.object())
            .ok_or_else(|| Error::from_hresult(HRESULT(0x8000_4002u32 as i32)))
    }
    /// The object's address.
    fn as_raw(&self) -> *mut c_void;
    /// How many references are held on the object, as `AddRef` then `Release` would answer:
    /// interfaces of it alive, none of them this crate's own (lists and views hold no
    /// references to what they name, as on D3D12).
    fn references(&self) -> u32;
}

/// The objects made from their addresses and given as them (`as_raw`'s address with its
/// count): every interface of this crate's but `ID3D12Object`.
pub trait Raw: Interface {
    /// # Safety
    /// `raw` is an `into_raw` of this interface, or its `as_raw` with a count given up.
    unsafe fn from_raw(raw: *mut c_void) -> Self;
    fn into_raw(self) -> *mut c_void;
}

/// An interface lent without a count (`windows::core::InterfaceRef`): for references a holder
/// keeps alive, read where a count's atomic changes would cost (every draw's).
pub struct InterfaceRef<'a, T>(std::mem::ManuallyDrop<T>, std::marker::PhantomData<&'a T>);

impl<'a, T: Raw> InterfaceRef<'a, T> {
    /// The object at `raw` (an `as_raw` of one alive), lent.
    ///
    /// # Safety
    /// The object outlives `'a`.
    pub unsafe fn from_raw(raw: std::ptr::NonNull<c_void>) -> Self {
        // SAFETY: the caller's; the reference made is never dropped, so no count is given up.
        Self(
            std::mem::ManuallyDrop::new(unsafe { T::from_raw(raw.as_ptr()) }),
            std::marker::PhantomData,
        )
    }

    /// `interface` lent for as long as it is borrowed.
    pub fn from_interface(interface: &'a T) -> Self {
        // SAFETY: a copy of the reference that is never dropped, alive while `interface` is.
        Self(
            std::mem::ManuallyDrop::new(unsafe { std::ptr::read(interface) }),
            std::marker::PhantomData,
        )
    }

    /// A reference with a count of its own.
    pub fn to_owned(&self) -> T {
        (*self.0).clone()
    }
}

impl<T> Clone for InterfaceRef<'_, T> {
    fn clone(&self) -> Self {
        // SAFETY: another uncounted copy, never dropped.
        Self(unsafe { std::ptr::read(&self.0) }, std::marker::PhantomData)
    }
}

impl<T> std::ops::Deref for InterfaceRef<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: fmt::Debug> fmt::Debug for InterfaceRef<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// What a parameter of an interface's type takes: a reference, an `Option` of one, or none
/// (`windows::core::Param`).
pub trait Param<T> {
    fn param(&self) -> Option<&T>;
}

impl<T: Interface> Param<T> for &T {
    fn param(&self) -> Option<&T> {
        Some(self)
    }
}

impl<T: Interface> Param<T> for Option<&T> {
    fn param(&self) -> Option<&T> {
        *self
    }
}

impl<T: Interface> Param<T> for &Option<T> {
    fn param(&self) -> Option<&T> {
        self.as_ref()
    }
}

impl<T: Interface> Param<T> for InterfaceRef<'_, T> {
    fn param(&self) -> Option<&T> {
        Some(self)
    }
}

impl<T: Interface> Param<T> for &InterfaceRef<'_, T> {
    fn param(&self) -> Option<&T> {
        Some(self)
    }
}

impl<T: Interface> Param<T> for T {
    fn param(&self) -> Option<&T> {
        Some(self)
    }
}

/// A COM object that is not one of this crate's: one its user makes (a table of `IUnknown`'s
/// methods first), given to an object to keep as private data, released when that object goes
/// (`SetPrivateDataInterface`).
#[repr(transparent)]
pub struct IUnknown(std::ptr::NonNull<c_void>);

#[repr(C)]
#[allow(non_snake_case)]
pub struct IUnknown_Vtbl {
    pub QueryInterface:
        unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    pub AddRef: unsafe extern "system" fn(*mut c_void) -> u32,
    pub Release: unsafe extern "system" fn(*mut c_void) -> u32,
}

// SAFETY: the COM objects given are free-threaded (their counts atomic).
unsafe impl Send for IUnknown {}
// SAFETY: as above.
unsafe impl Sync for IUnknown {}

impl IUnknown {
    /// `IUnknown`'s id, which every COM object answers to.
    pub const IID: GUID = GUID::from_u128(0x00000000_0000_0000_c000_000000000046);

    /// Takes the reference `raw` holds.
    ///
    /// # Safety
    /// `raw` is a live COM object (its first word its table of methods) and the caller gives up
    /// one reference to it.
    pub unsafe fn from_raw(raw: *mut c_void) -> Self {
        Self(std::ptr::NonNull::new(raw).expect("a COM object"))
    }

    pub fn as_raw(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    fn vtbl(&self) -> &IUnknown_Vtbl {
        // SAFETY: a COM object's first word is its table.
        unsafe { &**self.0.as_ptr().cast::<*const IUnknown_Vtbl>() }
    }
}

impl Clone for IUnknown {
    fn clone(&self) -> Self {
        // SAFETY: a live object.
        unsafe { (self.vtbl().AddRef)(self.as_raw()) };
        Self(self.0)
    }
}

impl Drop for IUnknown {
    fn drop(&mut self) {
        // SAFETY: the reference this holds.
        unsafe { (self.vtbl().Release)(self.as_raw()) };
    }
}

impl PartialEq for IUnknown {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for IUnknown {}

impl fmt::Debug for IUnknown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IUnknown({:p})", self.0)
    }
}

/// What an object keeps for `SetPrivateDataInterface`, until it goes.
#[derive(Clone, Debug)]
pub enum Private {
    Unknown(IUnknown),
    Object(Object),
}

/// What `SetPrivateDataInterface` takes: a foreign COM object or one of this crate's.
pub trait IntoPrivate {
    fn into_private(self) -> Private;
}

impl IntoPrivate for &IUnknown {
    fn into_private(self) -> Private {
        Private::Unknown(self.clone())
    }
}

impl<T: Interface> IntoPrivate for &T {
    fn into_private(self) -> Private {
        Private::Object(self.object())
    }
}

/// What every object has: a name and private data.
#[derive(Default)]
pub struct Common {
    pub(crate) name: Mutex<String>,
    pub(crate) private: Mutex<Vec<(GUID, Private)>>,
}

impl Common {
    pub(crate) fn set_private(&self, key: &GUID, data: Option<Private>) {
        let mut p = self.private.lock().unwrap_or_else(|e| e.into_inner());
        p.retain(|(k, _)| k != key);
        if let Some(d) = data {
            p.push((*key, d));
        }
    }
}

/// An object of this crate's whose `Common` the object's interfaces reach.
pub(crate) trait HasCommon {
    fn common(&self) -> &Common;
    /// Names the object's Vulkan objects too (a debugger's names).
    fn named(&self, _name: &str) {}
}

macro_rules! objects {
    ($($variant:ident: $name:ident($inner:ty) = $iid:literal $(, $alias:ident)*;)*) => {
        /// Any object of this crate's.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub enum Object {
            $($variant($name),)*
        }

        impl Object {
            fn common(&self) -> &Common {
                match self {
                    $(Object::$variant(o) => o.0.common(),)*
                }
            }

            fn named(&self, name: &str) {
                match self {
                    $(Object::$variant(o) => o.0.named(name),)*
                }
            }

            fn as_raw(&self) -> *mut c_void {
                match self {
                    $(Object::$variant(o) => Shared::as_ptr(&o.0) as *mut c_void,)*
                }
            }

            fn references(&self) -> u32 {
                match self {
                    $(Object::$variant(o) => Shared::strong_count(&o.0) as u32,)*
                }
            }
        }

        $(
            #[repr(transparent)]
            #[derive(Clone)]
            pub struct $name(pub(crate) Shared<$inner>);

            $(pub type $alias = $name;)*

            impl PartialEq for $name {
                fn eq(&self, other: &Self) -> bool {
                    Shared::ptr_eq(&self.0, &other.0)
                }
            }

            impl Eq for $name {}

            impl std::hash::Hash for $name {
                fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
                    (Shared::as_ptr(&self.0) as usize).hash(h)
                }
            }

            impl fmt::Debug for $name {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(f, concat!(stringify!($name), "({:p})"), Shared::as_ptr(&self.0))
                }
            }

            impl Interface for $name {
                const IID: GUID = GUID::from_u128($iid);
                fn object(&self) -> Object {
                    Object::$variant(self.clone())
                }
                fn from_object(object: Object) -> Option<Self> {
                    match object {
                        Object::$variant(o) => Some(o),
                        _ => None,
                    }
                }
                fn as_raw(&self) -> *mut c_void {
                    Shared::as_ptr(&self.0) as *mut c_void
                }
                fn references(&self) -> u32 {
                    Shared::strong_count(&self.0) as u32
                }
            }

            impl From<Arc<$inner>> for $name {
                fn from(inner: Arc<$inner>) -> Self {
                    Self(Shared::new(inner))
                }
            }

            impl Raw for $name {
                unsafe fn from_raw(raw: *mut c_void) -> Self {
                    // SAFETY: the caller's: an `into_raw` (or `as_raw` with a count given up).
                    Self(unsafe { Shared::from_raw(raw.cast::<$inner>()) })
                }
                fn into_raw(self) -> *mut c_void {
                    Shared::into_raw(self.0) as *mut c_void
                }
            }

            impl $name {
                /// The reference `raw` holds (`windows::core::Interface::from_raw`).
                ///
                /// # Safety
                /// `raw` is an `into_raw` of a `$name`, or its `as_raw` with a count given up.
                pub unsafe fn from_raw(raw: *mut c_void) -> Self {
                    unsafe { <Self as Raw>::from_raw(raw) }
                }

                /// The object's address, its count given to the caller (`from_raw` takes it
                /// back).
                pub fn into_raw(self) -> *mut c_void {
                    <Self as Raw>::into_raw(self)
                }

                /// The object at `*raw` (an `as_raw` of one alive), lent without a count; `None`
                /// for null.
                ///
                /// # Safety
                /// The object outlives the reference given.
                pub unsafe fn from_raw_borrowed(raw: &*mut c_void) -> Option<InterfaceRef<'_, Self>> {
                    std::ptr::NonNull::new(*raw).map(|p| unsafe { InterfaceRef::from_raw(p) })
                }

                /// Another reference to the object at `raw` (an `as_raw` of one alive).
                ///
                /// # Safety
                /// `raw` is the address `as_raw` gave of a `$name` still alive.
                pub unsafe fn from_raw_clone(raw: *const c_void) -> Self {
                    let raw = raw.cast::<$inner>();
                    // SAFETY: the caller's: an `Arc`'s object, alive.
                    unsafe {
                        Arc::increment_strong_count(raw);
                        Self(Shared::from_raw(raw))
                    }
                }
            }

            #[allow(non_snake_case)]
            impl $name {
                /// `ID3D12Object::SetName`.
                pub unsafe fn SetName<P: AsWide>(&self, name: P) -> Result<()> {
                    let name = name.to_string_lossy();
                    self.0.named(&name);
                    *self.0.common().name.lock().unwrap_or_else(|e| e.into_inner()) = name;
                    Ok(())
                }

                /// `SetPrivateDataInterface`: `data` kept until the object goes.
                pub unsafe fn SetPrivateDataInterface<P: IntoPrivate>(&self, key: *const GUID, data: P) -> Result<()> {
                    // SAFETY: the caller's id.
                    self.0.common().set_private(unsafe { &*key }, Some(data.into_private()));
                    Ok(())
                }
            }
        )*
    };
}

objects! {
    Device: ID3D12Device(crate::device::Device) = 0x189819f1_1db6_4b57_be54_1821339b85f7,
        ID3D12Device1, ID3D12Device2, ID3D12Device3, ID3D12Device4, ID3D12Device5,
        ID3D12Device6, ID3D12Device7, ID3D12Device8, ID3D12Device9, ID3D12Device10,
        ID3D12Device11, ID3D12Device12, ID3D12Device13, ID3D12Device14, ID3D12Device15;
    Resource: ID3D12Resource(crate::resource::Resource) = 0x696442be_a72e_4059_bc79_5b5c98040fad,
        ID3D12Resource1, ID3D12Resource2;
    Heap: ID3D12Heap(crate::resource::Heap) = 0x6b3b2502_6e51_45b3_90ee_9884265e8df3, ID3D12Heap1;
    DescriptorHeap: ID3D12DescriptorHeap(crate::descriptor::Heap) = 0x8efb471d_616c_4f49_90f7_127bb763fa51;
    RootSignature: ID3D12RootSignature(crate::root::Signature) = 0xc54a6b66_72df_4ee8_8be5_a946a1429214;
    PipelineState: ID3D12PipelineState(crate::pipeline::State) = 0x765a30f3_f624_4c6f_a828_ace948622445;
    StateObject: ID3D12StateObject(crate::pipeline::StateObject) = 0x47016943_fca8_4594_93ea_af258b55346d;
    CommandAllocator: ID3D12CommandAllocator(crate::list::Allocator) = 0x6102dee4_af59_4b09_b999_b44d73f09b24;
    CommandList: ID3D12GraphicsCommandList(crate::list::List) = 0x5b160d0f_ac1b_4185_8ba8_b3ae42a5a455,
        ID3D12CommandList, ID3D12GraphicsCommandList1, ID3D12GraphicsCommandList2,
        ID3D12GraphicsCommandList3, ID3D12GraphicsCommandList4, ID3D12GraphicsCommandList5,
        ID3D12GraphicsCommandList6, ID3D12GraphicsCommandList7, ID3D12GraphicsCommandList8,
        ID3D12GraphicsCommandList9, ID3D12GraphicsCommandList10;
    CommandQueue: ID3D12CommandQueue(crate::queue::Queue) = 0x0ec870a6_5d7e_4c22_8cfc_5baae07616ed;
    Fence: ID3D12Fence(crate::queue::Fence) = 0x0a753dcf_c4d8_4b91_adf6_be5a60d95a76, ID3D12Fence1;
    QueryHeap: ID3D12QueryHeap(crate::query::Heap) = 0x0d9658ae_ed45_469e_a61d_970ec583cab4;
    CommandSignature: ID3D12CommandSignature(crate::indirect::Signature) = 0xc36a797c_ec80_4f0a_8985_a7b2475082d1;
    Blob: ID3DBlob(crate::blob::Blob) = 0x8ba5fb08_5195_40e2_ac58_0d989c3a0102, ID3D10Blob;
    Debug: ID3D12Debug(crate::debug::Debug) = 0x344488b7_6846_474b_b989_f027448245e0,
        ID3D12Debug1, ID3D12Debug2, ID3D12Debug3, ID3D12Debug5, ID3D12Debug6;
    InfoQueue: ID3D12InfoQueue(crate::debug::InfoQueue) = 0x0742a90b_c387_483f_b946_30a7e4e61458, ID3D12InfoQueue1;
    Dred: ID3D12DeviceRemovedExtendedData(crate::debug::Dred) = 0x98931d33_5ae8_4791_aa3c_1a73a2934e71,
        ID3D12DeviceRemovedExtendedData1, ID3D12DeviceRemovedExtendedData2;
    DredSettings: ID3D12DeviceRemovedExtendedDataSettings(crate::debug::Dred) = 0x82bc481c_6b9b_4030_aedb_7ee3d1df1e63,
        ID3D12DeviceRemovedExtendedDataSettings1;
    ProtectedSession: ID3D12ProtectedResourceSession(crate::debug::Never) = 0x6cd696f4_f289_40cc_8091_5a6c0a099c3d;
    Factory: IDXGIFactory(crate::dxgi::Factory) = 0x7b7166ec_21c7_44ae_b21a_c9ae321ae369,
        IDXGIFactory1, IDXGIFactory2, IDXGIFactory3, IDXGIFactory4, IDXGIFactory5, IDXGIFactory6, IDXGIFactory7;
    Adapter: IDXGIAdapter(crate::dxgi::Adapter) = 0x2411e7e1_12ac_4ccf_bd14_9798e8534dc0,
        IDXGIAdapter1, IDXGIAdapter2, IDXGIAdapter3, IDXGIAdapter4;
    Output: IDXGIOutput(crate::dxgi::Output) = 0xae02eedb_c735_4690_8d52_5a8dc20213aa,
        IDXGIOutput1, IDXGIOutput2, IDXGIOutput3, IDXGIOutput4, IDXGIOutput5, IDXGIOutput6;
    SwapChain: IDXGISwapChain(crate::dxgi::SwapChain) = 0x310d36a0_d2e7_4c0a_aa04_6a9d23b8886a,
        IDXGISwapChain1, IDXGISwapChain2, IDXGISwapChain3, IDXGISwapChain4, IDXGISwapChainMedia;
    DxgiDevice: IDXGIDevice(crate::debug::Never) = 0x54ec77fa_1377_44e6_8c32_88fd5f44c84c;
}

/// `ID3D12Object`: any object, by its name and private data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ID3D12Object(pub Object);

impl Interface for ID3D12Object {
    const IID: GUID = GUID::from_u128(0xc4fec28f_7966_4e95_9f94_f431cb56c3b8);
    fn object(&self) -> Object {
        self.0.clone()
    }
    fn from_object(object: Object) -> Option<Self> {
        Some(Self(object))
    }
    fn as_raw(&self) -> *mut c_void {
        self.0.as_raw()
    }
    fn references(&self) -> u32 {
        // (less the one this `Object` holds)
        self.0.references() - 1
    }
}

#[allow(non_snake_case)]
impl ID3D12Object {
    pub unsafe fn SetName<P: AsWide>(&self, name: P) -> Result<()> {
        let name = name.to_string_lossy();
        self.0.named(&name);
        *self
            .0
            .common()
            .name
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = name;
        Ok(())
    }

    pub unsafe fn SetPrivateDataInterface<P: IntoPrivate>(
        &self,
        key: *const GUID,
        data: P,
    ) -> Result<()> {
        // SAFETY: the caller's id.
        self.0
            .common()
            .set_private(unsafe { &*key }, Some(data.into_private()));
        Ok(())
    }
}

/// A name as `SetName` takes it: a wide C string, or Rust text.
pub trait AsWide {
    fn to_string_lossy(&self) -> String;
}

impl AsWide for PCWSTR {
    fn to_string_lossy(&self) -> String {
        // SAFETY: the caller's string, NUL-terminated.
        unsafe { self.to_string() }.unwrap_or_default()
    }
}

impl AsWide for &str {
    fn to_string_lossy(&self) -> String {
        (*self).to_owned()
    }
}

impl AsWide for &String {
    fn to_string_lossy(&self) -> String {
        (*self).clone()
    }
}

impl AsWide for &HSTRING {
    fn to_string_lossy(&self) -> String {
        self.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_interfaces_bits_are_its_address() {
        let blob = ID3DBlob::new(b"bits");
        // (a structure's field copied from the interface, as callers fill `pResource`)
        let bits: *mut c_void = unsafe { std::mem::transmute_copy(&blob) };
        assert_eq!(bits, blob.as_raw());
        // (and one set to `as_raw`, read as the interface)
        let field: std::mem::ManuallyDrop<Option<ID3DBlob>> =
            unsafe { std::mem::transmute_copy(&blob.as_raw()) };
        assert_eq!(field.as_ref(), Some(&blob));
        assert_eq!(unsafe { field.as_ref().unwrap().GetBufferSize() }, 4);
        assert_eq!(blob.references(), 1);
        let again = blob.clone();
        assert_eq!(blob.references(), 2);
        drop(again);
        assert_eq!(blob.references(), 1);
        let raw = blob.clone().into_raw();
        assert_eq!(raw, blob.as_raw());
        drop(unsafe { ID3DBlob::from_raw(raw) });
        assert_eq!(blob.references(), 1);
        let weak = Shared::downgrade(&blob.0);
        drop(blob);
        assert!(weak.upgrade().is_none());
    }
}
