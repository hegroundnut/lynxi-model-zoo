import os
import os.path

import cv2
import numpy as np

from pathlib import Path

try:
    import xml.etree.cElementTree as ET
except ImportError:
    import xml.etree.ElementTree as ET

def convertoyolo(xmin, ymin, xmax, ymax, width, height, classname):
    label = np.zeros(5,)    # label index, cx, cy, w, h
    # bbox
    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(width - 1, xmax)
    ymax = min(height - 1, ymax)
    if classname == 'smoke':
        label[0] = 1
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
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        if xmin >= xmax or ymin >= ymax:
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
    save_img_path = './same_coco/images/val_fire_smoke/'
    save_label_path = save_img_path.replace('images', 'labels')

    check_folde(Path(save_img_path))
    check_folde(Path(save_label_path))

    list_file = "./val_list.txt"
    val_list = np.loadtxt(list_file, str, delimiter=' ')

    for i in range(val_list.shape[0]):
        image_path = val_list[i, 0]
        xml_path = val_list[i, 1]

        base_name = Path(image_path).stem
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
        Path(image_path).replace(image_path.replace('images', 'same_coco/images/val_fire_smoke'))

if __name__ == '__main__':
    run_process()
