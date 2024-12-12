import os
import os.path
import glob

import numpy as np
import torch
from torch.utils.data import random_split

from pathlib import Path

try:
    import xml.etree.cElementTree as ET
except ImportError:
    import xml.etree.ElementTree as ET

classes = ['with_mask', 'without_mask', 'mask_weared_incorrect']

def convertoyolo(xmin, ymin, xmax, ymax, width, height, classname):
    label = np.zeros(5,)    # label index, cx, cy, w, h
    # bbox
    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(width - 1, xmax)
    ymax = min(height - 1, ymax)
    
    label[0] = int(classes.index(classname))
    label[1] = (xmin + (xmax - xmin) / 2) / width  # cx
    label[2] = (ymin + (ymax - ymin) / 2) / height  # cy
    label[3] = (xmax -xmin) / width  # w
    label[4] = (ymax -ymin) / height  # h

    return label

def parsexml(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    filename = root.find('filename').text

    print(filename)
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)

    boxes = []
    # classnames = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        difficult = obj.find('difficult').text
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        if xmin >= xmax or ymin >= ymax:
            continue
        if name not in classes or int(difficult)==1:
            continue
        box = convertoyolo(xmin, ymin, xmax, ymax, width, height, name)
        boxes.append(box)
    return boxes
def get_file_path(list_file_path):
    xml_path = []
    img_path = []
    with open(list_file_path,'r') as f:
        lines = f.readlines()
        
        for line in lines:
            img,xml = line.strip().split(" ")
            xml_path.append(xml)
            img_path.append(img)
    return xml_path,img_path

def check_folde(name : Path):
    if not name.exists():
        name.mkdir(parents=True, exist_ok=True)

def run_process():
    save_img_path = './same_coco/images/val_face_mask/'
    save_label_path = save_img_path.replace('images', 'labels')

    check_folde(Path(save_img_path))
    check_folde(Path(save_label_path))

    # list_file = "./val_list.txt"
    # val_list = np.loadtxt(list_file, str, delimiter=' ')
    label_list = glob.glob('./annotations/*.xml')
    ratio = 0.8
    num_labels = len(label_list)
    num_train = int(num_labels * ratio)
    num_val = num_labels - num_train
    train_list, val_list = random_split(label_list, [num_train, num_val], generator=torch.Generator().manual_seed(0))

    for val_data in val_list:
        xml_path = val_data

        base_name = Path(xml_path).stem
        image_path = './images/' + str(base_name) + '.png'
        label_txt_file = os.path.join(save_label_path, base_name + '.txt')

        if (not Path(image_path).exists()) or (not Path(xml_path).exists()):
            print(image_path, xml_path)
            continue

        with open(label_txt_file, 'w') as f:
            label_array = parsexml(xml_path)
            if len(label_array) == 0:
                continue
            for idx, label in enumerate(label_array):

                str_label = str(int(label[0])) + ' ' + " ".join([str(f"{i}") for i in label[1:]]) + "\n"
                f.write(str_label)

        # move image to path
        Path(image_path).replace(image_path.replace('images', 'same_coco/images/val_face_mask'))

if __name__ == '__main__':
    run_process()
