import lynpy
import time
import argparse
from pathlib import Path

def check_model_path(weights):
    if 'Net_0' in weights:
        return [Path(weights)]
    else:
        all_weights = []
        weights_path = Path(weights).iterdir()
        for name in weights_path:
            if name.is_dir() and (name / 'Net_0').exists():
                all_weights.append(name/'Net_0')

        return all_weights
    
def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default="./runtime", help='test model')
    parser.add_argument('--device', type=int, default=0, help='device id')
    parser.add_argument('--switch-weight', type=str, default="./", help="the other model")
    parser.add_argument('--loop', type=int, default=100, help="loop count")
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parser_args()
    # print(args)

    weights = check_model_path(args.weights)
    for weight in weights:
        model = lynpy.Model(dev_id=args.device, path=str(weight), sync=True)
        model_switch = lynpy.Model(dev_id=args.device, path=args.switch_weight, sync=True)
        inputs_size, outputs_size = model.get_inout_size()
        inputs_Tensor = lynpy.Tensor(dev_id=args.device, size=inputs_size)
        outputs_Tensor = lynpy.Tensor(dev_id=args.device, size=outputs_size)
        switch_in, switch_out = model_switch.get_inout_size()
        inputs_swith_Tensor = lynpy.Tensor(dev_id=args.device, size=switch_in)
        outputs_swith_Tensor = lynpy.Tensor(dev_id=args.device, size=switch_out)

        loop = args.loop
        time_list = [0.0, 0.0]
        
        # 获取模型单独运行时耗时
        for i in range(loop):
            start = time.time()
            model(inputs_Tensor, outputs_Tensor)
            end = time.time()
            time_list[0] += (end - start)
        # model.synchronize()
        
        # 获取模型切换时耗时
        for i in range(loop):
            start = time.time()
            model(inputs_Tensor, outputs_Tensor)
            end = time.time()
            time_list[1] += (end - start)
            model_switch(inputs_swith_Tensor, outputs_swith_Tensor)            

        print('{} sync infer {} use:'.format(weight.parts[-2], loop))
        print('    sigle model use: {}ms'.format(time_list[0]*1000))
        print('    switch model use: {}ms'.format(time_list[1]*1000))
        print('    switch use: {}ms'.format((time_list[1] - time_list[0])*1000/loop))