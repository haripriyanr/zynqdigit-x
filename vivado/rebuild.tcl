# Rebuilt the ZynqDigit-X block design from the packaged HLS IP and vivado/design_1.tcl.
# Usage (from the repo root, after hls/package_ip.sh):
#   vivado -mode batch -source vivado/rebuild.tcl
# Optional full implementation:
#   RUN_IMPL=1 vivado -mode batch -source vivado/rebuild.tcl

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize [file join $script_dir ..]]
set ip_repo    [file join $repo_root hls build hls impl ip]
if {![file exists [file join $ip_repo component.xml]]} {
    error "Packaged HLS IP not found at $ip_repo. Run hls/package_ip.sh first."
}
set proj_dir [file join $script_dir build zynqdigit_system]
file mkdir [file dirname $proj_dir]
create_project zynqdigit_system $proj_dir -part xc7z010clg400-1 -force
set_property board_part allaboutfpga.com:edgez7_10:part0:1.0 [current_project]
set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog
source [file join $script_dir design_1.tcl]
validate_bd_design
save_bd_design
make_wrapper -files [get_files design_1.bd] -top
set wrapper [file join $proj_dir zynqdigit_system.gen sources_1 bd design_1 hdl design_1_wrapper.v]
add_files -norecurse $wrapper
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1
puts "Block design rebuilt in $proj_dir"

if {[info exists ::env(RUN_IMPL)] && $::env(RUN_IMPL) eq "1"} {
    launch_runs synth_1 -jobs 4
    wait_on_run synth_1
    launch_runs impl_1 -to_step write_bitstream -jobs 4
    wait_on_run impl_1
    write_hw_platform -fixed -include_bit -force \
        -file [file join $proj_dir design_1_wrapper.xsa]
}
