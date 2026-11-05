from samna.flasher import *

def find_xylo(device_type, set_up_clock=False, clk_rate=None):
    """
    Finds a connected Xylo device.
    The Rockpool functions to find a Xylo device is different for each model, 
    this function receives the device_type parameter (XyloA2 or XyloA3) and imports the corresponding function.
    Additionally, the function imports the set_xylo_core_clock_freq that allow the user to change the clock rate
    of the Xylo board, for example, for power measurements.
    """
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
    """
    Updates the firmware of the connected device.
    """
    d = get_programmable_devices()[0]
    print(d)
    program_fx3_flash(d, firmware_path)  # you don't need to unplug the board
    print_firmware_info_from_device(d)


def update_fpga_firmware(firmware_path):
    """
    Updates the fpga-firmware of the connected device.
    """
    d = get_programmable_devices()[0]
    print(d)
    program_fpga_flash(d, firmware_path)  # you don't need to unplug the board
    print_firmware_info_from_device(d)

if __name__ == "__main__":
    """
    Download the latest firmware of your device and update the paths below to be able 
    to update the firmware and fpga-firmware.
    """
    firmware_path = "/.../Xylo_firmware/motherBoardV2_0_14_0.img"
    fpga_firmware_path = "/.../Xylo_firmware/XyloA3TestBoard_2_3_1_6_0.bin"
    update_firmware(firmware_path=firmware_path)
    update_fpga_firmware(firmware_path=fpga_firmware_path)
