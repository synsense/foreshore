import numpy as np
import sys
from rockpool.devices.xylo.syns65302.xylo_a3_devkit_utils import find_xylo_a3_boards

def find_xylo():
    xylo_a3_node = find_xylo_a3_boards()
    try:
        xylo_node = xylo_a3_node[0]
        # print('device', xylo_node)
        # print('device', dir(xylo_node))
        return xylo_node     
    except IndexError:
        print("Xylo_a3 not found")  
