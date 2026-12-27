import glob
import os
import json

data_dir = os.path.join(os.path.expanduser('~'), "repo/genomix")

path_dic = {}
for i, i_path in enumerate(glob.glob(data_dir+"/**/**/*")):
    if 'ExpericalData' not in i_path:
        path_dic[f"file_{i}"] = i_path

json_obj = json.dumps(path_dic, indent = 4) 
print(json_obj)
# json.dump(json_obj, open("data_path.json", "w"))