import numpy as np
import tvm.ir
from tvm import relay
import tvm.relay
import tvm.relay
from tvm.relay.dataflow_pattern import *

from tvm.relay import *
from tvm.relay.dataflow_pattern import is_op, is_tuple, wildcard, is_constant
from tvm.relay.transform.transform import function_pass
from tvm.relay.transform.util import do_runing
from tvm.relay.transform import _ffi_api, re_construct_const
import lyngor as lyn


__all__ = [
    "OptYolov4",
]

@function_pass(opt_level=1, required=["InferType"])
class OptYolov4:
    def __init__(self):
        pass
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class cvtMish(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):   
                super(cvtMish, self).__init__()
                self.x = wildcard()
                self.const0 = is_constant()  
                self.less = is_op('less')(self.x, self.const0 )  
                self.great = is_op('greater')(self.x, self.const0 )    
                self.cast1 = is_op('cast')(self.less)    # less
                self.cast2 = is_op('cast')(self.great)   # great
                self.mul1 = is_op('multiply')(self.cast1, self.x )
                self.mul2 = is_op('multiply')(self.cast2, self.x )   
                self.exp1 = is_op('exp')(self.mul1)  
                self.const1 = is_constant()
                self.add1 = is_op('add')(self.exp1, self.const1)
                self.log1 = is_op('log')(self.add1)
                self.mul3 = is_op('multiply')(self.cast1, self.log1)
                self.add2 = is_op('add')(self.mul2, self.mul3)
                self.tanh1 = is_op('tanh')(self.add2)
                self.mul4 = is_op('multiply')(self.x, self.tanh1)
                self.pattern = self.mul4                         
            def callback(self, pre, post, node_map):   
                less_0 = node_map[self.less][0]   
                input_0 = less_0.args[0]               # 获取 less_0 的输入  
                in_shape = lyn.infer_shape(input_0) 
                x = input_0         
                if in_shape[-1] == 64 or in_shape[-1] == 32 :
                    fit0 = lyn.apu.mfit(x, th0=-1.5, th1=1, const0=0.2817264, const1=0.01492988, const2=0.58155591, const3=0.00472496, else0=0, else1=0, cfg=10, mask=0xFFFF)
                    fit1 = lyn.apu.mfit(x, th0=1, th1=3, const0=1.14393589, const1=-0.0197557, const2=-0.26581361, const3=0, else0=0, else1=0, cfg=9, mask=0xFFFF)
                    fit2 = lyn.apu.mfit(x, th0=-7, th1=-1.5, const0=-0.16423794, const1=-0.0131358, const2=-0.52324199, const3=0, else0=0, else1=0, cfg=9, mask=0xFFFF)
                    fit3 = lyn.apu.mfit(x, th0=3, th1=3.4028235e+38, const0=0, const1=1, const2=0, const3=0, else0=0, else1=0, cfg=8, mask=0xFFFF)
                    fit4 = lyn.apu.mfit(x, th0=-3.4028235e+38, th1=-7, const0=0, const1=0, const2=0, const3=0, else0=0, else1=0, cfg=8, mask=0xFFFF)
                    y = fit0 + fit1 + fit2 + fit3 + fit4 
                    y = relay.cast(y, 'float32')  
                    return y         
                else:
                    return post
                
        func = cvtMish().rewrite(func)   
        return func



