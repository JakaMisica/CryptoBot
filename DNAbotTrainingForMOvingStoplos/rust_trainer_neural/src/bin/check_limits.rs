use pollster;

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).unwrap();
    let caps = adapter.get_downlevel_capabilities();
    let limits = adapter.limits();
    
    println!("Max storage buffer binding size: {}", limits.max_storage_buffer_binding_size);
    println!("Max compute workgroups per dimension: {}", limits.max_compute_workgroups_per_dimension);
    println!("Max compute workgroup storage size: {}", limits.max_compute_workgroup_storage_size);
}
