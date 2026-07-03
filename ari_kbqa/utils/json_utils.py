import json
import os


# load json file
def load_json(file_path):
    with open(file_path,"r",encoding="UTF-8") as file:
        data=json.load(file)
    return data

# store json file
def store_json(data, file_path):
    parent = os.path.dirname(file_path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    with open(file_path, "w", encoding="UTF-8") as file:
        json.dump(data, file)

# load json file 1 line
def load_json_1_line(file_path):
    data=[]
    with open(file_path,"r",encoding="UTF-8") as file:
        for line in file:
            entry=json.loads(line.strip())
            data.append(entry)
    return data

def load_txt(file_path):
    data=[]
    with open(file_path, "r",encoding="UTF-8") as f:
        for index, i in enumerate(f.readlines()):
            data.append(i.strip())
    return data
