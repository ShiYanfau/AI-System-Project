
from tools import classify_position

class DataLoader:
    def __init__(self,dict):
        self.dict = dict

        self.make_map(self.dict['map'])


    def make_map(self,str_map): #把地图都划分出来了

        list_map = str_map.splitlines()

        grid_map = [list(line) for line in list_map] #

        start_position = classify_position(grid_map)['S']
        road_position = classify_position(grid_map)[' ']
        gold_postion = classify_position(grid_map)['G']
        pit_postion = classify_position(grid_map)['P']
        w_position = classify_position(grid_map)['W']
        bridge_position = classify_position(grid_map)['B']

        self.map = {
            'start_position':start_position,
            'exit_position':start_position, # 出口位置
            'road_position':road_position,
            'gold_position':gold_postion,
            'pit_position':pit_postion,
            'w_position':w_position,
            'bridge_position':bridge_position,
            'dead':(-1,-1)

        }

    def renew_map(self):



        return 0



# dict={
# "map": "XXXXXXXXXXXXXX\nXXXPXXXXXXXXXX\nXXX    WGXXXXX\nXXX XXXX XXXXX\nXXX XXXXWXXXXX\nXXX XXXX XXXXX\nXXXBXXXX XXXXX\nXXXGXXXX XXXXX\nXXX XPXX XXXXX\nXXX  BS  XXXXX\nXXXXXXXPXXXXXX\nXXXXXXXXXXXXXX"
# }
#
# a = DataLoader(dict)
















