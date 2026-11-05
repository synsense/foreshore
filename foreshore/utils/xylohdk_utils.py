from samna.flasher import *


def find_xylo(device_type, set_up_clock=False, clk_rate=None):
    if device_type == "XyloA2":
        from rockpool.devices.xylo.syns61201.xa2_devkit_utils import (
            find_xylo_a2_boards,
            set_xylo_core_clock_freq,
        )

        xylo_node = find_xylo_a2_boards()
    elif device_type == "XyloA3":
        from rockpool.devices.xylo.syns65302.xa3_devkit_utils import (
            find_xylo_a3_boards,
            set_xylo_core_clock_freq,
        )

        xylo_node = find_xylo_a3_boards()
    try:
        xylo_device = xylo_node[0]
        if set_up_clock:
            set_xylo_core_clock_freq(xylo_device, clk_rate)
            if clk_rate != 50:
                print(f"Clock freq. of Xylo is set to {clk_rate} MHz")
        return xylo_device
    except IndexError:
        print(f"{device_type} not found")


def update_firmware(firmware_path):
    d = get_programmable_devices()[0]
    print(d)
    program_fx3_flash(d, firmware_path)  # you don't need to unplug the board
    print_firmware_info_from_device(d)


def update_fpga_firmware(firmware_path):
    d = get_programmable_devices()[0]
    print(d)
    program_fpga_flash(d, firmware_path)  # you don't need to unplug the board
    print_firmware_info_from_device(d)


def read_write_buffers(device, filename, num_registers=371):
    from rockpool.devices.xylo.syns65302 import xa3_devkit_utils as hdkutils
    import csv

    read_buffer = hdkutils.new_xylo_read_buffer(device)
    write_buffer = hdkutils.new_xylo_write_buffer(device)
    fieldnames = ["register_number", "register_value"]
    with open(filename, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(num_registers):
            if i != 0:
                reg_value = hdkutils.read_register(
                    read_buffer=read_buffer, write_buffer=write_buffer, address=i
                )
                writer.writerow({"register_number": i, "register_value": reg_value[0]})


if __name__ == "__main__":
    firmware_path = "/.../Xylo_firmware/motherBoardV2_0_14_0.img"
    fpga_firmware_path = "/.../Xylo_firmware/XyloA3TestBoard_2_3_1_6_0.bin"
    update_firmware(firmware_path=firmware_path)
    update_fpga_firmware(firmware_path=fpga_firmware_path)
