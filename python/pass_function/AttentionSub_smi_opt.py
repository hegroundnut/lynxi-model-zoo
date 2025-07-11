import numpy as np
import tvm.ir
from tvm import relay
from tvm.relay.dataflow_pattern import *

from tvm.relay import *
from tvm.relay.dataflow_pattern import is_op, is_tuple, wildcard, is_constant
from tvm.relay.transform.transform import function_pass
from tvm.relay.transform.util import do_runing
from tvm.relay.transform import _ffi_api





@function_pass(opt_level=1, required=["InferType"])
class OptAttentionSub:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        var = func.params
        shape = [i.value if isinstance(i, tvm.tir.expr.IntImm) else i for i in var[0].type_annotation.shape]
        input_shape = shape[-1]

        class OptInput(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptInput, self).__init__()
                self.var1 = wildcard()
                self.var2 = wildcard()
                self.reshape_1 = is_op('reshape')(self.var1)
                self.transpose_1 = is_op('transpose')(self.reshape_1)
                self.reshape_2 = is_op('reshape')(self.var2)
                self.inputs = is_tuple([self.transpose_1, self.reshape_2])
                self.concat = is_op("concatenate")(self.inputs)
                self.reshape_3 = is_op('reshape')(self.concat)
                self.out = is_op('layout_transform')(self.reshape_3)
                self.pattern = self.out

            def callback(self, pre, post, node_map):
                # print("INFO: opt 52 suo input")
                input_1 = relay.reshape(node_map[self.var1][0], (1,1,input_shape,2))
                input_2 = relay.reshape(node_map[self.var2][0], (1,1,input_shape,1))
                out = relay.concatenate([input_1, input_2], axis=3)
                return out

        class OptInputTranspose(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptInputTranspose, self).__init__()
                self.var = wildcard()
                self.reshape_1 = is_op('reshape')(self.var)
                self.transpose_1 = is_op('transpose')(self.reshape_1)
                self.reshape_2 = is_op('reshape')(self.transpose_1)
                self.out = is_op('layout_transform')(self.reshape_2)
                self.pattern = self.out

            def callback(self, pre, post, node_map):
                # print("INFO: opt 52 suo transpose_axis input")
                out = relay.reshape(node_map[self.var][0], (1,1,input_shape,256))
                return out

        class OptPermuteOfRelu(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptPermuteOfRelu, self).__init__()
                self.var = wildcard()
                self.add_const = is_constant()
                self.lt1_2 = is_op('layout_transform')(self.var)
                self.squeeze_2 = is_op('squeeze')(self.lt1_2)
                self.relu_2 = is_op('nn.relu')(self.squeeze_2)
                self.reshape_2 = is_op('reshape')(self.relu_2)
                self.lt2_2 = is_op('layout_transform')(self.reshape_2)
                self.pattern = self.lt2_2

            def callback(self, pre, post, node_map):
                out = relay.nn.relu(node_map[self.var][0])
                return out

        class OptAttentionSub_3singleBranch(relay.dataflow_pattern.DFPatternCallback):
            '''
                目标 分别优化3个卷积后的transpose，3条分共减少4个transpose
            '''
            def __init__(self, end_reshape=False):
                super(OptAttentionSub_3singleBranch, self).__init__()
                self.check = True
                # Data
                self.input_1 = wildcard()
                # Graph
                self.lt1_2 = is_op('layout_transform')(self.input_1)
                self.squeeze_2 = is_op('squeeze')(self.lt1_2)
                self.reshape_2 = is_op('reshape')(self.squeeze_2)
                self.transpose_2 = is_op('transpose')(self.reshape_2)
                self.pattern =  self.transpose_2

            def callback(self, pre, post, node_map):
                input1 = node_map[self.input_1][0]
                input1_shape = relay.frontend.common.infer_shape(input1)
                pre_shape = relay.frontend.common.infer_shape(pre)
                if input1_shape == (1, 1, input_shape, 256) and pre_shape == (1, 4, input_shape, 64):
                    # 一个较短的分支
                    # print("=== INFO: in pass OptAttentionSub_singleBranch")
                    t1_new_shape = (1, input_shape, 64, 4)
                    t1 = relay.reshape(input1, t1_new_shape) # (1, 1, 1000, 256) -> (1,1000, 64, 4)
                    t2 = relay.transpose(t1, [0,3,1,2]) # (1,1000, 64, 4) -> (1,4, 1000, 64)
                    return t2
                elif input1_shape == (1, 1, input_shape, 256) and pre_shape == (1, 4, 64, input_shape):
                    # 两个较长的分支
                    # print("=== INFO: in pass OptAttentionSub_singleBranch")
                    t1_new_shape = (1, input_shape, 64, 4)
                    t1 = relay.reshape(input1, t1_new_shape) # (1, 1, 1000, 256) -> (1,1000, 64, 4)
                    t2 = relay.transpose(t1, [0,3,2,1]) # (1,1000, 64, 4) -> (1,4, 64, 1000)
                    return t2
                else:
                    # print("！！！！！！ INFO: in pass OptAttentionSub_singleBranch {} {}".format(input1_shape, pre_shape))
                    return post

        class OptAttentionSub_transposeAfterConcat(relay.dataflow_pattern.DFPatternCallback):
            '''
                目标 优化concat后的transpose，减少1个reshape和transpose; 一个小层(601 602)4处
            '''
            def __init__(self, end_reshape=False):
                super(OptAttentionSub_transposeAfterConcat, self).__init__()
                # Data
                self.input_1 = wildcard()
                # Graph
                self.transpose_1 = is_op('transpose')(self.input_1)
                self.reshape_2 = is_op('reshape')(self.transpose_1)
                self.transpose_2 = is_op('layout_transform')(self.reshape_2)
                self.pattern =  self.transpose_2

            def callback(self, pre, post, node_map):
                # import pdb;pdb.set_trace()
                input1 = node_map[self.input_1][0]
                input1_shape = relay.frontend.common.infer_shape(input1)
                pre_shape = relay.frontend.common.infer_shape(pre)
                if input1_shape == (4, input_shape, 64) and pre_shape == (1, 1, input_shape, 256):
                    # print("=== INFO: in pass OptAttentionSub_transposeAfterConcat")
                    t1 = relay.transpose(input1, [1, 2, 0]) # (1000, 64, 4)
                    t2 = relay.reshape(t1, pre_shape)
                    return t2
                elif input1_shape == (1, 4, input_shape, 64) and pre_shape == (1, 1, input_shape, 256):
                    # print("=== INFO: in pass OptAttentionSub_transposeAfterConcat")
                    t1 = relay.transpose(input1, [0, 2, 3, 1]) # (1, 4, 1000, 64) -> (1, 1000, 64, 4)
                    t2 = relay.reshape(t1, pre_shape)
                    return t2
                else:
                    # print("!!!!!! INFO: in pass OptAttentionSub_transposeAfterConcat {} {}".format(input1_shape, pre_shape))
                    return post

        class OptAttentionSub_softmax(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptAttentionSub_softmax, self).__init__()
                self.check = True
                # Data
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.input3 = wildcard()
                self.b3_mul_const = is_constant()

                self.b2b3_nn_batch_matmul = is_op('nn.batch_matmul')(self.input1, self.input2)
                self.b3_mul = is_op('multiply')(self.b2b3_nn_batch_matmul, self.b3_mul_const)
                self.b3_nn_softmax = is_op('nn.softmax')(self.b3_mul)
                self.m1_nn_batch_matmul_2 = is_op('nn.batch_matmul')(self.b3_nn_softmax, self.input3)
                self.pattern =  self.m1_nn_batch_matmul_2

            def callback(self, pre, post, node_map):
                splitAxis = 1
                splitnum = 4
                # 1 ,4, 1000, 64
                input1 = node_map[self.input1][0]
                input1_cut =relay.split(input1, splitnum, splitAxis)

                input2 = node_map[self.input2][0]
                input2_cut =relay.split(input2, splitnum, splitAxis)

                input3 = node_map[self.input3][0]
                input3_cut =relay.split(input3, splitnum, splitAxis)

                # batch_matmul
                batch_matmul_1_o = []
                mul_const = node_map[self.b3_mul_const][0] # (1000,)
                mul_const = relay.strided_slice(mul_const, [0,], [1,])

                # o h w i
                i_new = int(input_shape / 25)
                import numpy as np
                w2 = relay.const(np.ones(shape=(input_shape, 1, 1, 1)).astype("float32"))
                w3_sum = relay.const(np.ones(shape=(1, 1, 25, i_new)).astype("float32"))

                for i in range(splitnum):
                    # print("="*20, " !!! softmax opt !!! ", "="*20)
                    weight_tmp = input2_cut[i]
                    w_shape = relay.frontend.common.infer_shape(weight_tmp)
                    input1_new_shape = [w_shape[2], 1, 1, w_shape[3]]
                    input_tmp = relay.reshape(weight_tmp, input1_new_shape)

                    input2_tmp = input1_cut[i]
                    input_tmp = relay.multiply(input_tmp, mul_const)
                    o1 = relay.nn.conv2d(input2_tmp, input_tmp, data_layout="NHWC", kernel_layout="OHWI")

                    ###### max
                    # i : (1, 1, 1000, 1000)
                    use_pooling = True
                    # use_pooling == True : 79.12 fps; False : 73.1 fps
                    if use_pooling:
                        o1_tmp = relay.reshape(o1, [1, input_shape, 25, i_new])
                        pool1_o = relay.nn.max_pool2d(o1_tmp, (1, 25), layout="NHWC")
                        # o : (1, 1000, 1, 40)
                        c_new = int(i_new / 8)
                        pool1_o = relay.reshape(pool1_o, [1, input_shape, 8, c_new])
                        # o : (1, 1000, 8, 5)
                        pool2_o = relay.nn.max_pool2d(pool1_o, (1, 8), layout="NHWC")
                        # o : (1, 1000, 1, 5)
                        pool2_o = relay.reshape(pool2_o, [1, input_shape, c_new, 1])
                        # o : (1, 1000, 5, 1)
                        pool3_o = relay.nn.max_pool2d(pool2_o, (1, c_new), layout="NHWC")
                        # o : (1, 1000, 1, 1)
                        ### broad cast (1, 1000, 1, 1) -> (1, 1, 1000, 1000)
                        i1 = relay.reshape(pool3_o, (1, 1, input_shape, 1))
                    else:
                        import lyngor
                        i1 = lyngor.apu.topk(o1, 1, False)
                    max_o = relay.nn.conv2d(i1, w2, data_layout="NHWC", kernel_layout="OHWI")
                    # o : (1, 1, 1000, 1000)

                    ###### sub exp
                    sub_o = relay.subtract(o1, max_o)
                    exp_o = relay.exp(sub_o)

                    ###### sum
                    # i : (1, 1000, 25, 40)
                    # w : (1, 1, 25, 40)
                    i2 = relay.reshape(exp_o, (1, input_shape, 25, i_new))
                    sum_conv_o = relay.nn.conv2d(i2, w3_sum, data_layout="NHWC", kernel_layout="OHWI")
                    # o : (1, 1000, 1, 1)
                        ### broad cast (1, 1000, 1, 1) -> (1, 1, 1000, 1000)
                    i3 = relay.reshape(sum_conv_o, (1, 1, input_shape, 1))
                    # i : (1, 1, 1000, 1)
                    # w : (1000, 1, 1, 1)
                    sum_o = relay.nn.conv2d(i3, w2, data_layout="NHWC", kernel_layout="OHWI")
                    # o : (1, 1, 1000, 1000)
                    ###### divide
                    o2 = relay.divide(exp_o, sum_o)
                    # o : (1, 1, 1000, 1000)

                    input_tmp = o2
                    w_tmp = input3_cut[i]
                    w_shape = relay.frontend.common.infer_shape(w_tmp)
                    w_new_shape = [w_shape[2], 1, 1, w_shape[3]]
                    w_tmp2 = relay.reshape(w_tmp, w_new_shape)
                    o3 = relay.nn.conv2d(input_tmp, w_tmp2, data_layout="NHWC", kernel_layout="OHWI")

                    batch_matmul_1_o.append(o3)
                out = relay.concatenate(batch_matmul_1_o, axis=1)

                return out

        class OptAttentionSub_softmax_32(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptAttentionSub_softmax_32, self).__init__()
                self.check = True
                # Data
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.input3 = wildcard()
                self.b3_mul_const = is_constant()
                self.b2b3_nn_batch_matmul = is_op('nn.batch_matmul')(self.input1, self.input2)
                self.b3_reshape_3 = is_op('reshape')(self.b2b3_nn_batch_matmul)
                self.b3_mul = is_op('multiply')(self.b3_reshape_3, self.b3_mul_const)
                self.b3_nn_softmax = is_op('nn.softmax')(self.b3_mul)
                self.b3_reshape_4 = is_op('reshape')(self.b3_nn_softmax)
                self.m1_nn_batch_matmul_2 = is_op('nn.batch_matmul')(self.b3_reshape_4, self.input3)
                self.b3_reshape_5 = is_op('reshape')(self.m1_nn_batch_matmul_2)
                self.pattern =  self.b3_reshape_5

            def callback(self, pre, post, node_map):
                splitAxis = 0
                splitnum = 4
                # 4, 1000, 64
                input1 = node_map[self.input1][0]
                input1_cut =relay.split(input1, splitnum, splitAxis)

                input2 = node_map[self.input2][0]
                input2_cut =relay.split(input2, splitnum, splitAxis)

                input3 = node_map[self.input3][0]
                input3_cut =relay.split(input3, splitnum, splitAxis)

                # batch_matmul
                batch_matmul_1_o = []

                mul_const = node_map[self.b3_mul_const][0] # (1000,)
                mul_const = relay.strided_slice(mul_const, [0,], [1,]) # (1,)
                # mul_const = relay.nn.pad(mul_const, pad_width=((0, 24)), pad_value=1)
                # mul_const : 1024

                # o h w i
                import numpy as np
                # w2 = relay.const(np.ones(shape=(1024, 1, 1, 1)).astype("float32"))
                w2 = np.array([1,]*input_shape + [0,]*24).reshape((1024, 1, 1, 1)).astype("float32")
                w2 = relay.const(w2)

                w3_sum = relay.const(np.ones(shape=(1, 1, 32, 32)).astype("float32"))
                np_ninf = np.array([-np.inf]).astype("float16")[0]

                for i in range(splitnum):
                    # print("="*20, " !!! softmax opt !!! ", "="*20)
                    weight_tmp = input2_cut[i]
                    w_shape = relay.frontend.common.infer_shape(weight_tmp) # (1, 1000, 64)
                    input1_new_shape = [w_shape[1], 1, 1, w_shape[2]]
                    input_tmp = relay.reshape(weight_tmp, input1_new_shape) # (1000, 1, 1, 64)
                    input_tmp = relay.nn.pad(input_tmp, pad_width=((0, 24), (0,0), (0,0), (0,0)), pad_value=np_ninf)
                    # (1024, 1, 1, 64)

                    input2_tmp = input1_cut[i]
                    # w_new_shape = [1, ] + [int(i) for i in relay.frontend.common.infer_shape(input2_tmp)] # (1, 1, 1000, 64)
                    w_new_shape = [1, input_shape, 1, 64]
                    w_tmp2 = relay.reshape(input2_tmp, w_new_shape)

                    # i : (1, 1000, 1, 64)
                    # w :  (1024, 1, 1, 64)
                    o = relay.nn.conv2d(w_tmp2, input_tmp, data_layout="NHWC", kernel_layout="OHWI")
                    # o : 1, 1000, 1, 1024
                    # o = relay.reshape(o, [1, 1, 1000, 1024])
                    # o : 1, 1, 1000, 1024
                    o1 = relay.multiply(o, mul_const)
                    # o : 1, 1000, 1, 1024


                    ###### 3 轴 softmax
                    ###### max
                    # i : (1, 1, 1000, 1024)
                    o1_tmp = relay.reshape(o1, [1, input_shape, 32, 32])
                    pool1_o = relay.nn.max_pool2d(o1_tmp, (1, 32), layout="NHWC")
                    # o : (1, 1000, 1, 32)
                    pool1_o = relay.reshape(pool1_o, [1, input_shape, 4, 8])
                    # o : (1, 1000, 32, 1)
                    pool2_o = relay.nn.max_pool2d(pool1_o, (1, 4), layout="NHWC")
                    pool2_o = relay.reshape(pool2_o, [1, input_shape, 8, 1])
                    pool2_o = relay.nn.max_pool2d(pool2_o, (1, 8), layout="NHWC")

                    ### broad cast (1, 1000, 1, 1) -> (1, 1, 1000, 1000)
                    # i1 = relay.reshape(pool2_o, (1, 1, 1000, 1))
                    i1 = pool2_o
                    # i : (1, 1000, 1, 1)
                    # w : (1024, 1, 1, 1)
                    max_o = relay.nn.conv2d(i1, w2, data_layout="NHWC", kernel_layout="OHWI")
                    # o : (1, 1000, 1, 1024)

                    ###### sub exp
                    # o1 : ( 1, 1000, 1, 1024)
                    # max_o : (1, 1000, 1, 1024)
                    sub_o = relay.subtract(o1, max_o)
                    # o : (1, 1000, 1, 1024)
                    exp_o = relay.exp(sub_o)
                    # o : (1, 1000, 1, 1024)


                    ###### sum
                    # i : (1, 1000, 32, 32)
                    # w : (1, 1, 32, 32)
                    i2 = relay.reshape(exp_o, (1, input_shape, 32, 32))
                    sum_conv_o = relay.nn.conv2d(i2, w3_sum, data_layout="NHWC", kernel_layout="OHWI")
                    # o : (1, 1000, 1, 1)
                    ### broad cast (1, 1000, 1, 1) -> (1, 1, 1000, 1024)
                    # i3 = relay.reshape(sum_conv_o, (1, 1, 1000, 1))
                    i3 = sum_conv_o
                    # i : (1, 1000, 1, 1)
                    # w : (1024, 1, 1, 1)
                    sum_o = relay.nn.conv2d(i3, w2, data_layout="NHWC", kernel_layout="OHWI")
                    # o : (1, 1000, 1, 1024)

                    ###### divide
                    o2 = relay.divide(exp_o, sum_o)
                    # o : (1, 1000, 1, 1024)
                    o2 = relay.strided_slice(o2, [0, 0, 0, 0], [1, input_shape, 1, input_shape])
                    # o : (1, 1000, 1, 1000)

                    input_tmp = o2
                    w_tmp = input3_cut[i]
                    w_shape = relay.frontend.common.infer_shape(w_tmp)
                    w_new_shape = [w_shape[1], 1, 1, w_shape[2]]
                    w_tmp2 = relay.reshape(w_tmp, w_new_shape)
                    o3 = relay.nn.conv2d(input_tmp, w_tmp2, data_layout="NHWC", kernel_layout="OHWI")
                    o3 = relay.reshape(o3, (1, 1, input_shape, 64))

                    batch_matmul_1_o.append(o3)
                out = relay.concatenate(batch_matmul_1_o, axis=1)
                reshape5_new_shape = node_map[self.b3_reshape_5][0].attrs["newshape"]
                out = relay.reshape(out, reshape5_new_shape)
                # import pdb;pdb.set_trace()
                return out

        class OptConcat(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptConcat, self).__init__()
                self.var1 = wildcard()
                self.var2 = wildcard()
                self.w_const = is_constant()
                self.add_const = is_constant()
                self.layout_transform_1 = is_op('layout_transform')(self.var2)
                self.seqeeze_1 = is_op('squeeze')(self.layout_transform_1)
                self.inputs = is_tuple([self.var1, self.seqeeze_1])
                self.concat = is_op("concatenate")(self.inputs)
                self.reshape_1 = is_op('reshape')(self.concat)
                self.layout_transform_2 = is_op('layout_transform')(self.reshape_1)
                self.out = is_op('nn.conv2d')(self.layout_transform_2, self.w_const)
                self.out = is_op('add')(self.out, self.add_const)
                self.pattern = self.out

            def callback(self, pre, post, node_map):
                # print("INFO: opt 52 suo concat conv")
                add_to_conv = False
                add_to_conv1 = False
                input_1 = relay.layout_transform(relay.reshape(node_map[self.var1][0], (1,256,1,input_shape)), "NCHW", "NHWC")
                input_2 = node_map[self.var2][0]
                w_const_1, w_const_2 = relay.split(node_map[self.w_const][0], 2, 3)
                add_const = node_map[self.add_const][0]
                conv_1 = relay.nn.conv2d(input_1, w_const_1, data_layout="NHWC", kernel_layout="OHWI")
                conv_2 = relay.nn.conv2d(input_2, w_const_2, data_layout="NHWC", kernel_layout="OHWI")
                if add_to_conv:
                    if add_to_conv1:
                        conv_1 = relay.add(conv_1, add_const)
                    else:
                        conv_2 = relay.add(conv_2, add_const)
                out = relay.add(conv_1, conv_2)
                if not add_to_conv:
                    out = relay.add(out, add_const)
                return out

        class OptAdd(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptAdd, self).__init__()
                self.var1 = wildcard()
                self.var2 = wildcard()
                self.layout_transform_1 = is_op('layout_transform')(self.var2)
                self.seqeeze_1 = is_op('squeeze')(self.layout_transform_1)
                self.out = is_op("add")(self.var1, self.seqeeze_1)
                self.pattern = self.out

            def callback(self, pre, post, node_map):
                # print("INFO: opt 52 suo add")
                input_1 = relay.layout_transform(relay.reshape(node_map[self.var1][0], (1,256,1,input_shape)), "NCHW", "NHWC")
                input_2 = node_map[self.var2][0]
                add_out = relay.add(input_1, input_2)
                transform_out = relay.layout_transform(add_out, "NHWC", "NCHW")
                out = relay.reshape(transform_out, (1,256,input_shape))
                return out

        class RemoveUnusedOpMutator(tvm.relay.ExprMutator):
            def visit_call(self, call):
                if call.op == tvm.relay.op.get("layout_transform"):
                    if call.attrs['src_layout'] == call.attrs['dst_layout']:
                        return self.visit(call.args[0])
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("layout_transform"):
                        if call.attrs['dst_layout'] == call.args[0].attrs['src_layout']:
                            return self.visit(call.args[0].args[0])
                if call.op == tvm.relay.op.get("reshape"):
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("reshape"):
                        new_args = [self.visit(arg) for arg in call.args[0].args]
                        return relay.op.reshape(new_args[0], call.checked_type.shape)
                    if call.args[0].checked_type.shape == call.checked_type.shape:
                        return self.visit(call.args[0])

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

        class OptOut(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptOut, self).__init__()
                self.var = wildcard()
                self.layout_transform = is_op('layout_transform')(self.var)
                self.sequeeze = is_op('squeeze')(self.layout_transform)
                self.out = is_op('transpose')(self.sequeeze)
                self.pattern = self.out

            def callback(self, pre, post, node_map):
                # print("INFO: opt 52 suo output")
                out = relay.reshape(node_map[self.var][0], (1,input_shape,256))
                return out

        class OptConcatConv(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptConcatConv, self).__init__()
                self.var1 = wildcard()
                self.var2 = wildcard()
                self.var3 = wildcard()
                self.var4 = wildcard()
                self.w_const = is_constant()
                self.add_const = is_constant()
                self.inputs = is_tuple([self.var1, self.var2, self.var3, self.var4])
                self.concat = is_op('concatenate')(self.inputs)
                self.transpose = is_op('transpose')(self.concat)
                self.reshape = is_op('reshape')(self.transpose)
                self.conv = is_op('nn.conv2d')(self.reshape, self.w_const)
                self.out = is_op('add')(self.conv, self.add_const)
                self.pattern = self.out

            def callback(self, pre, post, node_map):
                # print("INFO: opt 52 suo concat conv")
                w_const = relay.reshape(node_map[self.w_const][0], (256,1,64,4))
                w1, w2, w3, w4 = relay.split(w_const, 4, 3)
                conv1 = relay.nn.conv2d(node_map[self.var1][0], relay.reshape(w1, [256,1,1,64]), data_layout="NHWC", kernel_layout="OHWI")
                conv1 = relay.add(conv1, node_map[self.add_const][0])
                conv2 = relay.nn.conv2d(node_map[self.var2][0], relay.reshape(w2, [256,1,1,64]), data_layout="NHWC", kernel_layout="OHWI")
                conv3 = relay.nn.conv2d(node_map[self.var3][0], relay.reshape(w3, [256,1,1,64]), data_layout="NHWC", kernel_layout="OHWI")
                conv4 = relay.nn.conv2d(node_map[self.var4][0], relay.reshape(w4, [256,1,1,64]), data_layout="NHWC", kernel_layout="OHWI")
                out = relay.add(conv1, conv2)
                out = relay.add(out, conv3)
                out = relay.add(out, conv4)
                return out

        class OptConvSplit(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptConvSplit, self).__init__()
                self.var = wildcard()
                self.w_const = is_constant()
                self.add_const = is_constant()
                self.conv = is_op('nn.conv2d')(self.var, self.w_const)
                self.add = is_op('add')(self.conv, self.add_const)
                self.reshape = is_op('reshape')(self.add)
                self.transpose = is_op('transpose')(self.reshape)
                self.out = is_op('split')(self.transpose)
                self.pattern = self.out

            def callback(self, pre, post, node_map):
                transpose_axes = [i.value for i in node_map[self.transpose][0].attrs["axes"]]
                if transpose_axes == [2,0,1]:
                    # print(f"INFO: opt 52 suo conv split, {transpose_axes}")
                    w_const = relay.reshape(node_map[self.w_const][0], (64,4,1,256))
                    add_const = relay.reshape(node_map[self.add_const][0], (64,4))
                    w1, w2, w3, w4 = relay.split(w_const, 4, 1)
                    a1, a2, a3, a4 = relay.split(add_const, 4, 1)
                    use_reshape = True
                    conv1 = relay.nn.conv2d(node_map[self.var][0], w1, data_layout="NHWC", kernel_layout="OHWI")
                    conv1 = relay.add(conv1, relay.reshape(a1, (64,)))
                    conv2 = relay.nn.conv2d(node_map[self.var][0], w2, data_layout="NHWC", kernel_layout="OHWI")
                    conv2 = relay.add(conv2, relay.reshape(a2, (64,)))
                    conv3 = relay.nn.conv2d(node_map[self.var][0], w3, data_layout="NHWC", kernel_layout="OHWI")
                    conv3 = relay.add(conv3, relay.reshape(a3, (64,)))
                    conv4 = relay.nn.conv2d(node_map[self.var][0], w4, data_layout="NHWC", kernel_layout="OHWI")
                    conv4 = relay.add(conv4, relay.reshape(a4, (64,)))
                    if use_reshape:
                        conv1 = relay.reshape(conv1, [1,input_shape,64])
                        conv2 = relay.reshape(conv2, [1,input_shape,64])
                        conv3 = relay.reshape(conv3, [1,input_shape,64])
                        conv4 = relay.reshape(conv4, [1,input_shape,64])
                    out = relay.Tuple([conv1, conv2, conv3, conv4])
                    return out
                elif transpose_axes == [2,1,0]:
                    # print(f"INFO: opt 52 suo conv split, {transpose_axes}")
                    w_const = relay.reshape(node_map[self.w_const][0], (64,4,1,256))
                    add_const = relay.reshape(node_map[self.add_const][0], (64,4))
                    w1, w2, w3, w4 = relay.split(w_const, 4, 1)
                    a1, a2, a3, a4 = relay.split(add_const, 4, 1)
                    conv1 = relay.nn.conv2d(node_map[self.var][0], w1, data_layout="NHWC", kernel_layout="OHWI")
                    conv1 = relay.add(conv1, relay.reshape(a1, (64,)))
                    conv1 = relay.transpose(conv1, [0,1,3,2])
                    conv2 = relay.nn.conv2d(node_map[self.var][0], w2, data_layout="NHWC", kernel_layout="OHWI")
                    conv2 = relay.add(conv2, relay.reshape(a2, (64,)))
                    conv2 = relay.transpose(conv2, [0,1,3,2])
                    conv3 = relay.nn.conv2d(node_map[self.var][0], w3, data_layout="NHWC", kernel_layout="OHWI")
                    conv3 = relay.add(conv3, relay.reshape(a3, (64,)))
                    conv3 = relay.transpose(conv3, [0,1,3,2])
                    conv4 = relay.nn.conv2d(node_map[self.var][0], w4, data_layout="NHWC", kernel_layout="OHWI")
                    conv4 = relay.add(conv4, relay.reshape(a4, (64,)))
                    conv4 = relay.transpose(conv4, [0,1,3,2])
                    out = relay.Tuple([conv1, conv2, conv3, conv4])
                    return out
                else:
                    return post
        """
            有顺序要求:
                010: OptAttentionSub
                020: OptAttentionSub_3singleBranch()
                030: OptAttentionSub_3singleBranch(True)

            无先后顺序要求:
                OptAttentionSub_transposeAfterConcat
        """

        func = OptInput().rewrite(func)
        func = OptPermuteOfRelu().rewrite(func)
        # 目标 mul Batch上层切分
        func = OptAttentionSub_softmax().rewrite(func)
        # func = OptAttentionSub_softmax_32().rewrite(func)
        # 目标 分别优化3个卷积后的transpose，3条分共减少4个transpose
        func = OptAttentionSub_3singleBranch().rewrite(func)
        func = OptAttentionSub_3singleBranch(end_reshape=True).rewrite(func)
        # 目标 优化concat后的transpose，减少1个reshape和transpose; 一个小层(601 602)4处
        func = OptAttentionSub_transposeAfterConcat().rewrite(func)
        func = OptConcat().rewrite(func)
        func = OptAdd().rewrite(func)
        func = relay.frontend.common.infer_type(func)
        func = RemoveUnusedOpMutator().visit(func)
        func = relay.frontend.common.infer_type(func)
        func = RemoveUnusedOpMutator().visit(func)
        func = relay.frontend.common.infer_type(func)
        func = RemoveUnusedOpMutator().visit(func)
        func = OptOut().rewrite(func)
        func = OptInputTranspose().rewrite(func)
        func = OptConvSplit().rewrite(func)
        # # func = OptConcatConv().rewrite(func) # before 100; after 96.4; ddr 2060000 -> 3596000
        return func

