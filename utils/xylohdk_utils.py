from rockpool.devices.xylo.syns65302.xa3_devkit_utils import find_xylo_a3_boards
from samna.flasher import *

def find_xylo():
    xylo_a3_node = find_xylo_a3_boards()
    try:
        xylo_node = xylo_a3_node[0]
        # print('device', xylo_node)
        # print('device', dir(xylo_node))
        return xylo_node     
    except IndexError:
        print("Xylo_a3 not found")  

def update_firmware(firmware_path):  
    d = get_programmable_devices()[0]
    print(d)
    program_fx3_flash(d,firmware_path)  # you don't need to unplug the board
    print_firmware_info_from_device(d)

def update_fpga_firmware(firmware_path):  
    d = get_programmable_devices()[0]
    print(d)
    program_fpga_flash(d,firmware_path)  # you don't need to unplug the board
    print_firmware_info_from_device(d)

if __name__ == "__main__":
    firmware_path = "/home/karlaburelo/Documents/Xylo_firmware/motherBoardV2_0_14_0.img"
    fpga_firmware_path = "/home/karlaburelo/Documents/Xylo_firmware/XyloA3TestBoard_2_3_1_6_0.bin"
    update_firmware(firmware_path = firmware_path)
    update_fpga_firmware(firmware_path = fpga_firmware_path)