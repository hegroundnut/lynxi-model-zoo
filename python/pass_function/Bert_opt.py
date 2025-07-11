from pass_function.common_pass import *
import lyngor as lyn

__all__ = [
    "BertAttentionSplit",
    "Bertchange",
    "BertReduceOperation",
    "Bertoptocpu",
    "Bertop2input",
    "Bertoptocpu2",
    "BertopSplit",
    "LayerNormReplace",
    "SoftmaxReplace",
    "mcvcparallel"
]

def re_construct_const(expr):
    if (
        isinstance(expr, tvm.relay.expr.Call)
        and (expr.op == tvm.relay.op.get("nn.conv2d"))
        ):
        kkernel_layout = expr.attrs['kernel_layout']
        if kkernel_layout != "OHWI":
            new_axis = [kkernel_layout.index(sstr) for sstr in "OHWI"]
            constData = expr.args[1].data.asnumpy().transpose(new_axis)
            const_data = relay.expr.const(constData, constData.dtype)
        else:
            const_data = expr.args[1]

    elif isinstance(expr, relay.Constant):
        const_shape = list(relay.frontend.common.infer_shape(expr))
        if const_shape.count(1) == len(const_shape) -1:
            constData = expr.data.asnumpy().reshape(np.prod(const_shape))
            const_data = relay.expr.const(constData, constData.dtype)
        else:
            const_data = expr

    else:
        raise NotImplementedError

    return const_data

@function_pass(opt_level=1, required=["InferType"])
class BertAttentionSplit:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class BertAttentionSplit(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(BertAttentionSplit, self).__init__()
                self.check = True
                # Data
                self.input = wildcard()
                self.b1_conv_const = is_constant()
                self.b2_conv_const = is_constant()
                self.b3_conv_const = is_constant()
                self.b1_add_const = is_constant()
                self.b2_add_const = is_constant()
                self.b3_add_const = is_constant()
                self.b3_mul_const = is_constant()
                self.b3_add_2_input = wildcard()
                self.m1_add_const = is_constant()
                # Graph
                self.m1_reshape_1 = is_op('reshape')(self.input)

                self.b1_conv_0 = is_op('nn.conv2d')(self.m1_reshape_1,self.b1_conv_const)
                self.b1_add_0 = is_op('add')(self.b1_conv_0, self.b1_add_const)
                self.b1_reshape_1 = is_op('reshape')(self.b1_add_0)
                self.b1_transpose_0 = is_op('transpose')(self.b1_reshape_1)
                self.b1_reshape_2 = is_op('reshape')(self.b1_transpose_0)
                self.b1_transpose_1 = is_op('transpose')(self.b1_reshape_2) | self.b1_transpose_0

                self.b2_conv_0 = is_op('nn.conv2d')(self.m1_reshape_1,self.b2_conv_const)
                self.b2_add_0 = is_op('add')(self.b2_conv_0, self.b2_add_const)
                self.b2_reshape_1 = is_op('reshape')(self.b2_add_0)
                self.b2_transpose_0 = is_op('transpose')(self.b2_reshape_1)
                self.b2_reshape_2 = is_op('reshape')(self.b2_transpose_0) | self.b2_transpose_0

                self.b3_conv_0 = is_op('nn.conv2d')(self.m1_reshape_1,self.b3_conv_const)
                self.b3_add_0 = is_op('add')(self.b3_conv_0, self.b3_add_const)
                self.b3_reshape_1 = is_op('reshape')(self.b3_add_0)
                self.b3_transpose_0 = is_op('transpose')(self.b3_reshape_1)
                self.b3_reshape_2 = is_op('reshape')(self.b3_transpose_0) | self.b3_transpose_0

                self.b2b3_nn_batch_matmul = is_op('nn.batch_matmul')(self.b2_reshape_2, self.b3_reshape_2)
                self.b2b3_reshape = is_op('reshape')(self.b2b3_nn_batch_matmul) | self.b2b3_nn_batch_matmul
                self.b3_mul = is_op('multiply')(self.b2b3_reshape, self.b3_mul_const)
                self.b3_add_1 = is_op('add')(self.b3_mul, self.b3_add_2_input)

                self.b3_nn_softmax = is_op('nn.softmax')(self.b3_add_1)
                self.b3_reshape = is_op('reshape')(self.b3_nn_softmax) | self.b3_nn_softmax

                self.m1_nn_batch_matmul_2 = is_op('nn.batch_matmul')(self.b3_reshape, self.b1_transpose_1)
                self.m1_reshape_ = is_op('reshape')(self.m1_nn_batch_matmul_2) | self.m1_nn_batch_matmul_2
                self.m1_transpose_1 = is_op('transpose')(self.m1_reshape_)
                self.m1_reshape_3 = is_op('reshape')(self.m1_transpose_1)

                self.pattern =  self.m1_reshape_3

            def callback(self, pre, post, node_map):
                import lyngor
                input_0 = node_map[self.input][0] # (28, 128, 768)
                m1_reshape_1 = node_map[self.m1_reshape_1][0]
                input_shape = relay.frontend.common.infer_shape(input_0)
                if len(input_shape) == 2 and input_shape[0] % 384 == 0:
                    batch_dim = input_shape[0] // 384
                    input_dim = 384
                    w_dim = input_shape[-1]
                else:
                    batch_dim = input_shape[0]
                    input_dim = input_shape[1] # 128 the dim of input
                    w_dim = input_shape[2] # 1024 the dim of model parameter
                headnum = int(w_dim/64)
                splitnum = 12
                # print("Now in pattern")
                # import pdb;pdb.set_trace()
                bert_change = False
                if batch_dim == 28 or (batch_dim >= 4 and input_dim == 384):
                    bert_change = True
                if bert_change == False:
                    return post
                # Graph
                new_m1_reshape_2 = relay.reshape(input_0, [batch_dim, 1, input_dim, w_dim]) # (28, 1, 128, 768)

                #weight(768,1,1,768)
                new_conv2d_0_weight1_list = relay.split(node_map[self.b1_conv_const][0], splitnum, 0)  #splitnum*(768/splitnum, 1, 1, 768)
                new_conv2d_0_weight2_list = relay.split(node_map[self.b2_conv_const][0], splitnum, 0)
                new_conv2d_0_weight3_list = relay.split(node_map[self.b3_conv_const][0], splitnum, 0)

                new_add1_list = relay.split(node_map[self.b1_add_const][0], splitnum, 0) #splitnum*(768/splitnum,)
                new_add2_list = relay.split(node_map[self.b2_add_const][0], splitnum, 0)
                new_add3_list = relay.split(node_map[self.b3_add_const][0], splitnum, 0)
                new_out = []
                for i in range(splitnum):
                    # (14, 1, 128, 768/splitnum)
                    new_conv2d_output1 = relay.nn.conv2d(new_m1_reshape_2, new_conv2d_0_weight1_list[i], data_layout="NHWC", kernel_layout="OHWI")
                    new_conv2d_output2 = relay.nn.conv2d(new_m1_reshape_2, new_conv2d_0_weight2_list[i], data_layout="NHWC", kernel_layout="OHWI")
                    new_conv2d_output3 = relay.nn.conv2d(new_m1_reshape_2, new_conv2d_0_weight3_list[i], data_layout="NHWC", kernel_layout="OHWI")

                    # (28, 1, 128, 768/splitnum)
                    new_add1 = relay.add(new_conv2d_output1, new_add1_list[i])
                    new_add2 = relay.add(new_conv2d_output2, new_add2_list[i])
                    new_add3 = relay.add(new_conv2d_output3, new_add3_list[i])

                    new_reshape1 = relay.reshape(new_add1, [batch_dim, input_dim, int(headnum/splitnum), 64])#(28, 128, 1, 64)
                    new_reshape2 = relay.reshape(new_add2, [batch_dim, int(headnum/splitnum), input_dim, 64])#(28, 1, 128, 64)
                    new_reshape3 = relay.reshape(new_add3, [batch_dim, int(headnum/splitnum), input_dim, 64])#(28, 1, 128, 64)

                    if node_map[self.b1_transpose_1][0].args[0].args[0].op.name == 'add' and node_map[self.b1_transpose_1][0].args[0].op.name == 'reshape':
                        new_reshape1 = relay.transpose(new_reshape1, node_map[self.b1_transpose_0][0].attrs["axes"])
                    elif node_map[self.b1_transpose_1][0].args[0].args[0].op.name == 'transpose' and node_map[self.b1_transpose_1][0].args[0].op.name == 'reshape':
                        new_reshape1 = relay.transpose(new_reshape1, [0, 2, 3, 1])

                    new_batch_matmul_output_tmp = relay.nn.batch_matmul(new_reshape2, new_reshape3)  #(28, 1, 128, 128)

                    new_mul_tmp = relay.multiply(new_batch_matmul_output_tmp, node_map[self.b3_mul_const][0])#(28, 1, 128, 128)
                    new_b3_add_tmp = relay.add(new_mul_tmp, node_map[self.b3_add_2_input][0])#(28, 1, 128, 128)
                    new_b3_softmax_tmp = relay.nn.softmax(new_b3_add_tmp, axis=node_map[self.b3_nn_softmax][0].attrs["axis"])#(28, 1, 128, 128)
                    new_batch_matmul2_output_tmp = relay.nn.batch_matmul(new_b3_softmax_tmp, new_reshape1)#(28, 1, 128, 128)
                    new_batch_matmul2_reshape = relay.reshape(new_batch_matmul2_output_tmp, [batch_dim, 1, input_dim, -1])
                    new_out.append(new_batch_matmul2_reshape)

                new_call = relay.concatenate([new_out[0], new_out[1]], -1)
                for i in range(2, len(new_out)):
                    new_call = relay.concatenate([new_call, new_out[i]], -1)
                return new_call

        func = BertAttentionSplit().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class Bertchange: #bert
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class BertReshapeRewrite(tvm.relay.ExprMutator):
            def visit_call(self, call):
                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                new_call = tvm.relay.Call(new_fn, new_args, call.attrs)
                if new_call.op == tvm.relay.op.get("topk"):
                    attrs = new_call.attrs
                    axis = attrs['axis']
                    ret_type = attrs['ret_type']
                    if ret_type == 'values':
                        input = new_call.args[0]
                        new_max = relay.max(input, axis=axis, keepdims=True)
                        return new_max

                if new_call.op == tvm.relay.op.get("squeeze"):
                    in_shape = infer_shape(new_call.args[0])
                    out_shape = infer_shape(new_call)
                    if in_shape == out_shape:
                        return new_call.args[0]
                    else:
                        new_call = relay.reshape(new_call.args[0], out_shape)
                        return new_call

                if new_call.op == tvm.relay.op.get("reshape"):
                    add = new_call.args[0]
                    if isinstance(add, relay.expr.Call) and add.op == tvm.relay.op.get("add"):
                        reshape1 = add.args[0]
                        reshape2 = add.args[1]
                        if isinstance(reshape1, relay.expr.Call) and isinstance(reshape2, relay.expr.Call) \
                        and reshape1.op == tvm.relay.op.get("reshape") and reshape2.op == tvm.relay.op.get("reshape"):
                            newshape = new_call.attrs['newshape']
                            new_reshape1 = relay.reshape(reshape1.args[0], newshape)
                            new_reshape2 = relay.reshape(reshape2.args[0], newshape)
                            new_call = relay.add(new_reshape1, new_reshape2)
                            return new_call



                return new_call
        func = BertReshapeRewrite().visit(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class BertReduceOperation:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class BertAfterAttentionSub(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(BertAfterAttentionSub, self).__init__()
                # Data
                self.input = wildcard()
                # Graph
                self.max = is_op('max')(self.input)
                self.pattern = self.max

            def getMinDivided(self, a, b_list):
                for _ in b_list:
                    if (a % _) == 0 and a != _:
                        return [int(a / _), _]
                return []

            def maxToMaxPool_3D(self, input, max):
                '''
                    input : 3D
                    (N, H, W), axis = -1, keepdims = True
                    (N, H, 1, C), axis = -1, keepdims = True
                    TODO: (N, H, W, 1), axis = -1, keepdims = True
                '''
                # import ipdb;ipdb.set_trace()
                b_list = [265, 32, 25, 24, 20, 8, 5, 1]
                origin_input_shape = relay.frontend.common.infer_shape(input)
                while True:
                    max_input_shape = relay.frontend.common.infer_shape(input)
                    if len(max_input_shape) == 3:
                        # (N, H, W)
                        reduce_dim_value = max_input_shape[-1]
                    elif len(max_input_shape) == 4:
                        # (N, H, 1, W)
                        reduce_dim_value = max_input_shape[-1] # TODO : 合并
                    else:
                        return None
                        ####### TODO

                    new_dims = self.getMinDivided(reduce_dim_value, b_list)
                    # ------
                    # print(new_dims)
                    assert len(new_dims) == 2
                    new_shape = [max_input_shape[0], max_input_shape[1], ] + new_dims
                    # (N, H, W) -> (N, H, X, Y)
                    pool2_o = relay.reshape(input, new_shape)
                    # (N, H, X, Y) -> (N, H, 1, Y)
                    input = relay.nn.max_pool2d(pool2_o, (1, new_dims[0]), layout="NHWC")
                    # ------

                    tmp_input_shape = relay.frontend.common.infer_shape(input)
                    # print(tmp_input_shape)

                    if tmp_input_shape[-1] == 1:
                        break

                # (N, H)
                return input
                # # (N, H, 1, 1)
                # if len(origin_input_shape) == 3:
                #     new_shape = [origin_input_shape[0], origin_input_shape[1], 1]
                #     # (N, H, 1, 1) -> (N, H, 1)
                #     o = relay.reshape(input, new_shape)
                #     return o
                # else:
                #     return None

            def callback(self, pre, post, node_map):
                # print("*"*20, "-- BertReuceOperation --", "*"*20)
                # Data
                input = node_map[self.input][0]
                max_input_shape = relay.frontend.common.infer_shape(input)
                matched_max = node_map[self.max][0]
                max_axis, max_keepdims, max_exclude = GetRelayOpParams.get_params(matched_max, "max")

                if max_axis == None or len(max_axis) > 1 or len(max_input_shape) not in [3, 4]:
                    return post
                axis = max_axis[0]
                axis =  axis if axis > 0 else len(max_input_shape) + axis
                if axis != len(max_input_shape) - 1:
                    # Not reduce in last dims.
                    return post
                elif max_input_shape[-1] == 1:
                    if not max_keepdims:
                        new_shape = list(max_input_shape)[0:-1]
                        return relay.reshape(post.args[0], new_shape)
                    return post.args[0]

                if len(max_input_shape) == 4:
                    # 4D --(rehsape)-> 3D : [N, H, W, C] -> [N, H*W, C]
                    new_shape = [max_input_shape[0], max_input_shape[1]*max_input_shape[2], max_input_shape[3]]
                    if max_input_shape[1] == 512 and max_input_shape[2] == 512 and max_input_shape[3] == 7:
                        return post
                    input = relay.reshape(input, new_shape)

                # (N, *, *') -> (N, *)
                maxpool_output = self.maxToMaxPool_3D(input, matched_max)
                if maxpool_output == None:
                    # print("return post")
                    return post

                if max_keepdims == 1:
                    # 3D: in: N H W -> out: N H 1
                    # 4D: in: N H W C -> out: N H W 1
                    new_shape = list(max_input_shape)[0:-1] + [1,]
                else:
                    # 3D: in: N H W -> out: N H
                    # 4D: in: N H W C -> out: N H W
                    new_shape = list(max_input_shape)[0:-1]
                output = relay.reshape(maxpool_output, new_shape)
                # print(output)
                # if len(max_input_shape) == 4:
                #     new_shape_4D = []
                #     if max_keepdims == 1:
                #         # 4D: in: N H W C -> out: N H W 1
                #         new_shape_4D = list(max_input_shape)[0:-1] + [1,]
                #     else:
                #         # 4D: in: N H W C -> out: N H W
                #         new_shape_4D = list(max_input_shape)[0:-1]
                #     output = relay.reshape(maxpool_output, new_shape_4D)
                # else:
                #     if max_keepdims == 1:
                #         output = maxpool_output
                #     else:
                #         # 3D: in: N H W -> out: N H
                #         new_shape_3D = list(max_input_shape)[0:-1]
                #         output = relay.reshape(maxpool_output, new_shape_3D)
                # import ipdb;ipdb.set_trace()
                return output
        class OptSum(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptSum, self).__init__()
                # Data
                self.input = wildcard()
                # Graph
                # input -> sum/mean -> out
                self.op = is_op('sum')(self.input) | is_op('mean')(self.input)
                self.pattern = self.op

            def callback(self, pre, post, node_map):
                def is_transform(num):
                    import numpy as np
                    base_num = 32
                    limit_num = 2048
                    kernel_limit = 255
                    scale = int(np.ceil(num / kernel_limit))
                    if num <= 255:
                        return True, int(num), 1
                    if limit_num < ((scale + 1) * base_num):
                        return False, None, None
                    if num > (limit_num * kernel_limit):
                        return False, None, None

                    for ih in range(scale, num):
                        if limit_num < ((ih) * base_num):
                            break
                        if num % ih == 0:
                            return True, int(num/ih), (ih)
                    return False, None, None

                input = node_map[self.input][0]
                op_input_shape = relay.frontend.common.infer_shape(input)
                matched_op = node_map[self.op][0]
                op_name = matched_op.op.name
                # print("*"*20, f"BertReuceOperation --- {op_name}", "*"*20) # show ------
                op_axis, op_keepdims, op_exclude = GetRelayOpParams.get_params(matched_op, op_name)
                if op_axis == None: # None means reduce all.
                    return post
                axis = op_axis[0] if op_axis[0] > 0 else op_axis[0] + len(op_input_shape)
                if axis != (len(op_input_shape)-1) or op_input_shape[-1] % 32 != 0 or \
                    len(op_input_shape) not in [3, 4]:
                    if len(op_input_shape) == 3 and op_input_shape[-1] == 120 and op_name == "mean":
                        # import pdb;pdb.set_trace()
                        i2 = relay.reshape(input, (op_input_shape[0], op_input_shape[1], 6, 20))
                        weight = relay.const((np.ones(shape=(1, 1, 6, 20)) / 120).astype("float32"))
                        sum_conv_o = relay.nn.conv2d(i2, weight, data_layout="NHWC", kernel_layout="OHWI")
                        return relay.reshape(sum_conv_o, [op_input_shape[0], op_input_shape[1], 1])
                    if len(op_input_shape) == 2 and op_input_shape[-1] == 768 and op_name == "mean":
                        # import pdb;pdb.set_trace()
                        i2 = relay.reshape(input, (op_input_shape[0], 1, 1, 768))
                        weight = relay.const((np.ones(shape=(1, 1, 1, 768)) / 768).astype("float32"))
                        sum_conv_o = relay.nn.conv2d(i2, weight, data_layout="NHWC", kernel_layout="OHWI")
                        return relay.reshape(sum_conv_o, [op_input_shape[0], 1])
                    if len(op_input_shape) == 3 and op_input_shape[-1] == 6625 and op_name == "sum":
                        # import pdb;pdb.set_trace()
                        i2 = relay.reshape(input, (op_input_shape[0], op_input_shape[1], 53, 125))
                        weight = relay.const(np.ones(shape=(1, 1, 53, 125)).astype("float32"))
                        sum_conv_o = relay.nn.conv2d(i2, weight, data_layout="NHWC", kernel_layout="OHWI")
                        return relay.reshape(sum_conv_o, [op_input_shape[0], op_input_shape[1], 1])
                    if op_input_shape == (1,1,1,1000) and op_name == "sum" and len(op_axis) == 1 and op_axis[0].value in [3, -1]:
                        weight = relay.const(np.ones(shape=(1, 1, 1, 1000)).astype("float32"))
                        sum_conv_o = relay.nn.conv2d(input, weight, data_layout="NHWC", kernel_layout="OHWI")
                        return sum_conv_o
                    if op_input_shape == (1,1,1,1001) and op_name == "sum" and len(op_axis) == 1 and op_axis[0].value in [3, -1]:
                        weight = relay.const(np.ones(shape=(1, 1, 1, 1001)).astype("float32"))
                        sum_conv_o = relay.nn.conv2d(input, weight, data_layout="NHWC", kernel_layout="OHWI")
                        return sum_conv_o
                    if op_input_shape == (1, 376, 376) and op_name == "sum" and len(op_axis) == 1 and op_axis[0].value in [2, -1]:
                        weight = relay.const(np.ones(shape=(1, 1, 1, 376)).astype("float32"))
                        input = relay.reshape(input, (1, 1, 376, 376))
                        sum_conv_o = relay.nn.conv2d(input, weight, data_layout="NHWC", kernel_layout="OHWI")
                        sum_conv_o = relay.reshape(sum_conv_o, (1, 376, 1))
                        return sum_conv_o
                    if op_input_shape == (4, 376, 376) and op_name == "sum" and len(op_axis) == 1 and op_axis[0].value in [2, -1]:
                        weight = relay.const(np.ones(shape=(1, 1, 1, 376)).astype("float32"))
                        input = relay.reshape(input, (1, 4, 376, 376))
                        sum_conv_o = relay.nn.conv2d(input, weight, data_layout="NHWC", kernel_layout="OHWI")
                        sum_conv_o = relay.reshape(sum_conv_o, (4, 376, 1))
                        return sum_conv_o
                    if op_input_shape == (1, 4, 376, 376) and op_name == "sum" and len(op_axis) == 1 and op_axis[0].value in [1]:
                        weight = np.eye(376, dtype='float32').reshape(376, 1, 1, 376)
                        weight = relay.const(np.concatenate([weight, weight, weight, weight], axis=1))
                        sum_conv_o = relay.nn.conv2d(input, weight, data_layout="NHWC", kernel_layout="OHWI", kernel_size=[4, 1])
                        sum_conv_o = relay.reshape(sum_conv_o, (1, 376, 376))
                        return sum_conv_o
                    if op_input_shape[-1] == 5000 and len(op_input_shape) == 3 and op_name == "sum" and len(op_axis) == 1 and op_axis[0].value in [-1, 2]:
                        weight = relay.const(np.ones(shape=(1, 1, 50, 100)).astype("float32"))
                        input = relay.reshape(input, (op_input_shape[0], -1, 50, 100))
                        sum_conv_o = relay.nn.conv2d(input, weight, data_layout="NHWC", kernel_layout="OHWI", kernel_size=[1, 50])
                        sum_conv_o = relay.reshape(sum_conv_o, (op_input_shape[0], -1, 1))
                        return sum_conv_o
                    return post
                # print([op_name, op_input_shape, op_axis, op_keepdims, op_exclude]) # show ------
                # 4D/3D adapt - get 3D input shape
                input_shape_3D = [] # 3D shape
                if len(op_input_shape) == 4:
                    input_shape_3D = [op_input_shape[0], op_input_shape[1]*op_input_shape[2], op_input_shape[3]]
                else:
                    input_shape_3D = op_input_shape
                # infer output shape
                output_shape = list(op_input_shape[0:-1])
                if op_keepdims:
                    output_shape += [1,]
                n = int(input_shape_3D[-1] / 32)
                is_succ, kernel_size, scale = is_transform(n)
                if not is_succ:
                    return post
                # Gen new graph : reshape -> conv2d -> reshape
                # reshape : iShape[-1] --split--> n * 32
                i2 = relay.reshape(input, (input_shape_3D[0], input_shape_3D[1], kernel_size, scale*32))
                # conv2d weight
                weight_value = 1
                if op_name == "mean":
                    weight_value = 1.0 / input_shape_3D[-1]
                weight = relay.const((np.ones(shape=(1, 1, kernel_size, scale*32)) * weight_value).astype("float32"))
                # conv2d
                sum_conv_o = relay.nn.conv2d(i2, weight, data_layout="NHWC", kernel_layout="OHWI")
                # reshape
                i3 = relay.reshape(sum_conv_o, output_shape)
                return i3
        class OptConvReshapeAdd(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(OptConvReshapeAdd, self).__init__()
                # Data And Op
                self.conv0 = is_op('nn.conv2d')
                self.conv0_i = wildcard()
                self.conv0_w = wildcard()
                self.add0 = is_op('add')
                self.add0_const = is_constant()
                self.reshape0 = is_op('reshape')
                # Pattern Graph : conv2d - reshape - add
                self.conv0_o = self.conv0(self.conv0_i, self.conv0_w)
                self.reshape0_o = self.reshape0(self.conv0_o)
                self.add0_o = self.add0(self.reshape0_o, self.add0_const)
                self.pattern = self.add0_o

            def callback(self, pre, post, node_map):
                # print("*"*20, "OptConvReshapeAdd", "*"*20) # show ------
                # Data And Op
                conv0_o = node_map[self.conv0_o][0]
                add0_const = node_map[self.add0_const][0]
                matched_reshape0 = node_map[self.reshape0_o][0]
                add0_const_shape = relay.frontend.common.infer_shape(add0_const)
                if len(add0_const_shape) != 1:
                    return post
                # New Graph : conv2d - add - reshape
                conv_o_shape = relay.frontend.common.infer_shape(conv0_o)
                if conv_o_shape[-1] != add0_const_shape[-1]:
                    return post
                reshape0_newshape, _ = GetRelayOpParams.get_params(matched_reshape0, "reshape")
                add0_o = relay.add(conv0_o, add0_const)
                reshape0_o = relay.reshape(add0_o, reshape0_newshape)
                return reshape0_o

        func = BertAfterAttentionSub().rewrite(func)
        func = OptSum().rewrite(func)
        func = OptConvReshapeAdd().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class Bertoptocpu:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class Bertoptocpu(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Bertoptocpu, self).__init__()
                # Data
                self.input = is_var()
                self.m1_take_const = is_constant()
                # # Graph
                self.m1_cast = is_op('cast')(self.input)
                self.m1_take = is_op('take')(self.m1_take_const, self.m1_cast)
                self.pattern = self.m1_take

            def callback(self, pre, post, node_map):

                # from lyngor import bert_to_cpu
                # if not bert_to_cpu:
                #     print("Warning: find bert graph opt; you can set lyngor.bert_to_cpu = True to open it!")
                #     return post
                input0 = node_map[self.m1_take][0].args[1].args[0]
                take_const = node_map[self.m1_take][0].args[0]
                new_input = tvm.relay.annotation.compiler_begin(input0, "cpu")
                new_cast=relay.cast(new_input, dtype=pre.args[1].attrs["dtype"])
                new_take=relay.take(take_const, new_cast, axis=pre.attrs["axis"], mode=pre.attrs["mode"])
                new_cast2=relay.cast(new_take, dtype="float16")
                new_cpu_end = tvm.relay.annotation.compiler_end(new_cast2 , "cpu")
                new_cast3=relay.cast(new_cpu_end, dtype="float32")

                return new_cast3

        return Bertoptocpu().rewrite(func)

@function_pass(opt_level=1, required=["InferType"])
class Bertop2input:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class Bertop2input(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Bertop2input, self).__init__()
                # Data
                self.input0 = wildcard()
                self.input1 = wildcard()
                self.b0_take_const = is_constant()
                self.b0_add_const = is_constant()
                self.b1_take_const = is_constant()
                # Graph - Branch 0
                self.b0_cast = is_op('cast')(self.input0)
                self.b0_take = is_op('take')(self.b0_take_const, self.b0_cast)
                # self.b0_add = is_op('add')(self.b0_add_const, self.b0_take)
                # Graph - Branch 1
                self.b1_cast = is_op('cast')(self.input1)
                self.b1_take = is_op('take')(self.b1_take_const, self.b1_cast)
                # Graph - merge
                self.m_add = is_op('add')(self.b0_take, self.b1_take)
                self.b0_add = is_op('add')(self.m_add, self.b0_add_const)
                # Pattern
                self.pattern = self.b0_add

            def callback(self, pre, post, node_map):
                # print("bertop2input ..")
                # from lyngor import bert_to_cpu
                # if not bert_to_cpu:
                #     print("Warning: find bert graph opt; you can set lyngor.bert_to_cpu = True to open it!")
                #     return post
                # Data - Branch 0
                input0 = node_map[self.input0][0] # b0_cast's input - input_ids
                b0_cast_op = node_map[self.b0_cast][0]
                b0_cast_args = GetRelayOpParams().get_params(b0_cast_op, "cast")
                b0_take_op = node_map[self.b0_take][0]
                b0_take_const = node_map[self.b0_take_const][0]
                b0_take_args = GetRelayOpParams().get_params(b0_take_op, "take")
                b0_add_const = node_map[self.b0_add_const][0]
                # Graph - Branch 0
                # new_input0 = tvm.relay.annotation.compiler_begin(input0, "cpu")
                b0_cast_o = relay.cast(input0, *b0_cast_args)
                b0_cast_o_shape = infer_shape(b0_cast_o)
                # b0_cast_o = relay.reshape(b0_cast_o, b0_cast_o_shape)

                b0_take_o = relay.take(b0_take_const, b0_cast_o, *b0_take_args)
                const_shape = infer_shape(b0_take_const)
                if np.prod(const_shape) > 64 * 1024:#128k
                    # 1024
                    log = np.log2(const_shape[-1])
                    indices = 2 ** int(np.floor(log))
                    if log.is_integer():
                        indices = indices // 2 
                    # indices = 2 ** int(np.floor(np.log2(const_shape[-1])))
                    if 0 < indices < const_shape[-1]:
                        new_consts = b0_take_const.data.asnumpy()
                        new_consts = np.split(new_consts, [indices], axis=-1)
                        b0_take_o1 = relay.take(relay.const(new_consts[0]), b0_cast_o, *b0_take_args)
                        b0_take_o2 = relay.take(relay.const(new_consts[1]), b0_cast_o, *b0_take_args)
                        b0_take_o = relay.concatenate([b0_take_o1, b0_take_o2], axis = -1)


                # b0_add_o = relay.add(b0_take_o, b0_add_const)
                # Data - Branch 1
                input1 = node_map[self.input1][0]
                b1_cast_op = node_map[self.b1_cast][0]
                b1_cast_args = GetRelayOpParams().get_params(b1_cast_op, "cast")
                b1_take_op = node_map[self.b1_take][0]
                b1_take_args = GetRelayOpParams().get_params(b1_take_op, "take")
                b1_take_const = node_map[self.b1_take_const][0]
                # Graph - Branch 1
                # new_input1 = tvm.relay.annotation.compiler_begin(input1, "cpu")
                b1_cast_o = relay.cast(input1, *b1_cast_args)
                b1_cast_o_shape = infer_shape(b1_cast_o)
                b1_cast_o = relay.reshape(b1_cast_o, b1_cast_o_shape)
                b1_take_o = relay.take(b1_take_const, b1_cast_o, *b1_take_args)
                const_shape = infer_shape(b1_take_const)
                if np.prod(const_shape) > 64 * 1024:#128k
                    # indices = 2 ** int(np.floor(np.log2(const_shape[-1])))
                    log = np.log2(const_shape[-1])
                    indices = 2 ** int(np.floor(log))
                    if log.is_integer():
                        indices = indices // 2
                    if 0 < indices < const_shape[-1]:
                        new_consts = relay.split(b1_take_const, [indices], axis = -1)
                        b1_take_o1 = relay.take(new_consts[0], b1_cast_o, *b1_take_args)
                        b1_take_o2 = relay.take(new_consts[1], b1_cast_o, *b1_take_args)
                        b1_take_o = relay.concatenate([b1_take_o1, b1_take_o2], axis = -1)

                # Graph - merge
                m_add_o = relay.add(b0_take_o, b1_take_o)
                b0_add_o = relay.add(m_add_o, b0_add_const)

                return b0_add_o

        class Bertop2input2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Bertop2input2, self).__init__()
                # Data

                self.input0 = wildcard()
                self.input1 = wildcard()
                self.b0_take_const = is_constant()
                self.b0_add_const = is_constant()
                self.b1_take_const = is_constant()
                # Graph - Branch 0
                self.b0_cast = is_op('cast')(self.input0)
                self.b0_take = is_op('take')(self.b0_take_const, self.b0_cast)
                # self.b0_reshape2 = is_op('reshape')(self.b0_take)
                # Graph - Branch 1
                self.b1_reshape = is_op('reshape')(self.input1)
                self.b1_take = is_op('take')(self.b1_take_const, self.b1_reshape)
                # self.b1_reshape2 = is_op('reshape')(self.b1_take)
                # Graph - merge
                self.m_add = is_op('add')(self.b0_take, self.b1_take)
                self.b0_add = is_op('add')(self.m_add, self.b0_add_const)
                # Pattern
                self.pattern = self.b0_add

            def callback(self, pre, post, node_map):
                # print("bertop2input2 ..")
                input0 = node_map[self.input0][0] # b0_cast's input - input_ids
                b0_cast = node_map[self.b0_cast][0]
                # b0_reshape2 = node_map[self.b0_reshape2][0]
                b0_cast_args = GetRelayOpParams().get_params(b0_cast, "cast")
                b0_take = node_map[self.b0_take][0]
                b0_take_const = node_map[self.b0_take_const][0]
                b0_take_args = GetRelayOpParams().get_params(b0_take, "take")
                b0_add_const = node_map[self.b0_add_const][0]
                # Graph - Branch 0
                # new_input0 = tvm.relay.annotation.compiler_begin(input0, "cpu")
                b0_reshape_o = relay.cast(input0, *b0_cast_args)
                const_shape = infer_shape(b0_take_const)
                if np.prod(const_shape) > 64 * 1024:#128k
                    indices = 2 ** int(np.floor(np.log2(const_shape[-1])))
                    if 0 < indices < const_shape[-1]:
                        new_consts = relay.split(b0_take_const, [indices], axis = -1)
                        b0_take_o1 = relay.take(new_consts[0], b0_reshape_o, *b0_take_args)
                        b0_take_o2 = relay.take(new_consts[1], b0_reshape_o, *b0_take_args)
                        b0_take_o = relay.concatenate([b0_take_o1, b0_take_o2], axis = -1)
                # b0_reshape2_o = relay.reshape(b0_take_o, b0_shape2)
                # b0_add_o = relay.add(b0_take_o, b0_add_const)
                # Data - Branch 1
                input1 = node_map[self.input1][0] # b0_cast's input - input_ids
                b1_reshape = node_map[self.b1_reshape][0]
                b1_shape = b1_reshape.attrs['newshape']
                b1_take_op = node_map[self.b1_take][0]
                b1_take_const = node_map[self.b1_take_const][0]
                b1_take_args = GetRelayOpParams().get_params(b1_take_op, "take")
                # Graph - Branch 1
                # new_input1 = tvm.relay.annotation.compiler_begin(input1, "cpu")
                b1_reshape_o = relay.reshape(input1, b1_shape)
                b1_take_o = relay.take(b1_take_const, b1_reshape_o, *b1_take_args)
                const_shape = infer_shape(b1_take_const)
                if np.prod(const_shape) > 64 * 1024:#128k
                    new_consts = relay.split(b1_take_const, [2 ** int(np.floor(np.log2(const_shape[-1])))], axis = -1)
                    b1_take_o1 = relay.take(new_consts[0], b1_reshape_o, *b1_take_args)
                    b1_take_o2 = relay.take(new_consts[1], b1_reshape_o, *b1_take_args)
                    b1_take_o = relay.concatenate([b1_take_o1, b1_take_o2], axis = -1)
                # b1_reshape2_o = relay.reshape(b1_take_o, b1_shape2)

                # Graph - merge
                m_add_o = relay.add(b0_take_o, b1_take_o)
                b0_add_o = relay.add(m_add_o, b0_add_const)

                return b0_add_o

        func = Bertop2input().rewrite(func)
        # func = Bertop2input2().rewrite(func)

        return func

@function_pass(opt_level=1, required=["InferType"])
class Bertoptocpu2:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class Bertoptocpu2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Bertoptocpu2, self).__init__()
                # Data
                self.input = is_var()
                # # Graph
                self.m1_cast =  is_op('cast')(self.input)
                self.m1_reshape = is_op('reshape')( self.m1_cast)
                self.m2_cast =  is_op('cast')(self.m1_reshape)
                self.pattern=self.m2_cast

            def callback(self, pre, post, node_map):
                input0 = node_map[self.m1_cast][0].args[0]
                new_input = tvm.relay.annotation.compiler_begin(input0, "cpu")
                new_cast1 = relay.cast(new_input, dtype=pre.args[0].args[0].attrs["dtype"])
                new_reshape = relay.reshape(new_cast1,newshape=pre.args[0].attrs["newshape"])
                new_cast2 = relay.cast(new_reshape, dtype="float16")
                new_cpu_end = tvm.relay.annotation.compiler_end(new_cast2 , "cpu")
                new_cast3 = relay.cast(new_cpu_end, dtype="float32")
                return new_cast3

        return Bertoptocpu2().rewrite(func)
    
@function_pass(opt_level=1, required=["InferType"])
class BertopSplit:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class BertopSplit1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(BertopSplit1, self).__init__()
                #Data
                self.input = wildcard()
                self.input_const1 = is_constant()
                self.input_const2 = is_constant()
                #Graph
                self.input_cast = is_op('cast')(self.input)
                self.const1_take = is_op('take')(self.input_const1, self.input_cast)
                self.const2_take = is_op('take')(self.input_const2, self.input_cast)
                self.tuple = is_tuple([self.const1_take, self.const2_take])
                self.concate = is_op('concatenate')(self.tuple)
                self.pattern = self.concate
                
            def callback(self, pre, post, node_map):
                input = node_map[self.input_cast][0].args[0]
                input_shape = infer_shape(input)
                batch_size = input_shape[0]
                
                const1 = node_map[self.input_const1][0]
                const1_take_op = node_map[self.const1_take][0]
                const1_take_args = GetRelayOpParams().get_params(const1_take_op, "take")
                
                const2 = node_map[self.input_const2][0]
                const2_take_op = node_map[self.const2_take][0]
                const2_take_args = GetRelayOpParams().get_params(const2_take_op, "take")
                
                if len(input_shape) == 2 and batch_size > 4:
                    # print("BertopSplit ..")
                    chunks = batch_size // 4
                    remain = batch_size % 4
                    chunk = []
                    if remain > 0:
                        for i in range(chunks):
                            chunk.append((i+1)*4)
                    else:
                        for i in range(chunks-1):
                            chunk.append((i+1)*4)
                    chunknum = len(chunk) + 1
                    new_input = relay.split(input, chunk, axis=0)
                    out = []
                    for i in range(chunknum):
                        cast = relay.cast(new_input[i], dtype="int32")
                        take1 = relay.take(const1, cast, *const1_take_args)
                        take2 = relay.take(const2, cast, *const2_take_args)
                        new_take = relay.concatenate([take1, take2], axis=-1)
                        out.append(new_take)
                    out = relay.concatenate(out, axis=0)
                    return out
                else:
                    return post
        
        func = BertopSplit1().rewrite(func)
        return func  
    
@function_pass(opt_level=1, required=["InferType"])
class LayerNormReplace:
    def __init__(self):
        pass
    
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        
        class GatherLayerNormPatternCallback(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(GatherLayerNormPatternCallback, self).__init__()
                
                self.inp = wildcard()
                self.galpha = is_constant()
                self.gbeta = is_constant()
                self.epsilon = is_constant()
                
                self.gabs = is_op('abs')(self.inp)
                self.gtopk = is_op('topk')(self.gabs)
                self.gdivideMax = is_op('divide')(self.inp, self.gtopk)
                self.gmean_sum = is_op('nn.conv2d')(self.gdivideMax, is_constant())
                self.gmean_sub = is_op('add')(self.gdivideMax, self.gmean_sum)
                self.gvar_mul = is_op('multiply')(self.gmean_sub, self.gmean_sub)
                self.gvar_sum = is_op('nn.conv2d')(self.gvar_mul, is_constant())
                self.gmax_mul = is_op('multiply')(self.gtopk, self.gtopk)
                self.geps_mul = is_op('divide')(self.epsilon, self.gmax_mul)
                self.gadd_eps = is_op('add')(self.gvar_sum, self.geps_mul)
                self.gstd = is_op('sqrt')(self.gadd_eps)

                self.gln_out = is_op('divide')(self.gmean_sub, self.gstd)

                self.broad_mac = is_op('lyn_broad_mac')(self.gln_out, self.galpha, self.gbeta)
                self.pattern = self.broad_mac
                
            def callback(self, pre, post, node_map):
                # print("GatherLayerNormPatternCallback ..")
                inp = node_map[self.inp][0]
                galpha = node_map[self.galpha][0]
                gbeta = node_map[self.gbeta][0]
                epsilon = node_map[self.epsilon][0]
                gamma = re_construct_const(galpha)
                beta = re_construct_const(gbeta)
                
                if isinstance(epsilon, (relay.expr.Constant)):
                    epsilon = epsilon.data.asnumpy()
                    assert np.all(epsilon == epsilon.flatten()[0])
                    epsilon = float(epsilon.flatten()[0])
                else:
                    float(epsilon)
                assert isinstance(epsilon, float)
                out = relay.nn.layer_norm(inp,
                                          gamma=gamma,
                                          beta=beta,
                                          axis=-1,
                                          epsilon=float(epsilon),
                                          center=True,
                                          scale=True,
                                        )
                return out

        class LayerNormAccOpInference(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(LayerNormAccOpInference, self).__init__()
                self.inp = wildcard()
                self.galpha = is_constant()
                self.gbeta = is_constant()

                self.gout = is_op('nn.layer_norm')(self.inp, self.galpha, self.gbeta)
                self.pattern = self.gout

            def callback(self, pre, post, node_map):
                
                @lyn.apu.register_acc_op
                def layer_norm_op(*args, **kwargs):
                    pass
                
                # print("LayerNormAccOpInference ..")
                inp = node_map[self.inp][0]
                galpha = node_map[self.galpha][0]
                gbeta = node_map[self.gbeta][0]
                gout = node_map[self.gout][0]

                acc_op_name = "lyn_layer_norm_accop"

                acc_func_name = 40
                params = get_accop_params(inp, gout, acc_func_name)

                return layer_norm_op(inp, galpha, gbeta, acc_op_name=acc_op_name, params=params)
            
        func = GatherLayerNormPatternCallback().rewrite(func)
        func = LayerNormAccOpInference().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])
class SoftmaxReplace:
    def __init__(self):
        pass
    
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class GatherSoftmaxPatternCallback(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(GatherSoftmaxPatternCallback, self).__init__()          
                # Data
                self.input = wildcard()
                
                self.reshape1 = is_op('reshape')(self.input)
                self.maxpool1 = is_op('nn.max_pool2d')(self.reshape1)
                self.reshape2 = is_op('reshape')(self.maxpool1)
                self.maxpool2 = is_op('nn.max_pool2d')(self.reshape2)
                self.reshape3 = is_op('reshape')(self.maxpool2)
                self.maxpool3 = is_op('nn.max_pool2d')(self.reshape3)
                self.reshape4= is_op('reshape')(self.maxpool3)
                self.conv1 = is_op('nn.conv2d')(self.reshape4, is_constant())
                self.reshape5 = is_op('reshape')(self.conv1)
                self.add = is_op('add')(self.input, self.reshape5)
                self.exp = is_op('exp')(self.add)
                # self.reshape6 = is_op('reshape')(self.exp)
                self.conv2 = is_op('nn.conv2d')(self.exp, is_constant())
                # self.reshape7 = is_op('reshape')(self.conv2)
                self.divide = is_op('divide')(self.exp, self.conv2)
                self.pattern = self.divide                 
                
            def callback(self, pre, post, node_map):
                # print("GatherSoftmaxPatternCallback ..")
                input = node_map[self.input][0]
                new_softmax = relay.nn.softmax(input)
                return new_softmax
            
        class SoftmaxSplit(tvm.relay.ExprMutator):
            def visit_call(self, call):
                if isinstance(call, tvm.relay.expr.Call) and call.op.name == "nn.softmax":
                    add_node = call.args[0]
                    batch = infer_shape(add_node)[0]
                    if batch == 14:
                        # print("Softmax Split ..")
                        split =  relay.split(add_node, 2, axis=0)
                        softmax0 = relay.nn.softmax(split[0])
                        softmax1 = relay.nn.softmax(split[1])
                        output = relay.concatenate([softmax0, softmax1], axis=0)
                        return self.visit(output)
                    
                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)               
            
        class SoftmaxAccOpInference(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(SoftmaxAccOpInference, self).__init__()
                self.input = wildcard()
                
                self.gout = is_op('nn.softmax')(self.input)
                self.pattern = self.gout
                
            def callback(self, pre, post, node_map):              
                @lyn.apu.register_acc_op
                def softmax_op(*args, **kwargs):
                    pass
                
                # print("SoftmaxAccOpInference ..")
                inp = node_map[self.input][0]
                gout = node_map[self.gout][0]

                acc_op_name = "lyn_softmax"
                params = get_accop_params(inp, gout, acc_func_name=2)

                return softmax_op(inp, acc_op_name=acc_op_name, params=params)                        
        
        func = GatherSoftmaxPatternCallback().rewrite(func)
        func = SoftmaxSplit().visit(func)
        func = SoftmaxAccOpInference().rewrite(func)
        return func

@function_pass(opt_level=1, required=["InferType"])     
class mcvcparallel:
    def __init__(self):
        pass 
    
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        class mcvcpara14(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(mcvcpara14, self).__init__()
                self.input0 = wildcard()
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.input3 = wildcard()
                
                self.reshape0 = is_op('reshape')(self.input0)
                self.reshape1 = is_op('reshape')(self.input1)
                self.reshape2 = is_op('reshape')(self.input2)
                self.reshape3 = is_op('reshape')(self.input3)
                
                self.gelu0 = is_op('lyn_Sswap')(is_constant(), self.reshape0)
                self.gelu1 = is_op('lyn_Sswap')(is_constant(), self.reshape1)
                self.gelu2 = is_op('lyn_Sswap')(is_constant(), self.reshape2)
                self.gelu3 = is_op('lyn_Sswap')(is_constant(), self.reshape3)
                
                self.conv0 = is_op('nn.conv2d')(self.gelu0, is_constant())
                self.conv1 = is_op('nn.conv2d')(self.gelu1, is_constant())
                self.conv2 = is_op('nn.conv2d')(self.gelu2, is_constant())
                self.conv3 = is_op('nn.conv2d')(self.gelu3, is_constant())
                
                self.add = is_op('add')(self.conv0, is_constant())
                self.add0 = is_op('add')(self.add, self.conv1)
                self.add1 = is_op('add')(self.add0, self.conv2)
                self.add2 = is_op('add')(self.add1, self.conv3) 
                self.reshape = is_op('reshape')(self.add2)
                
                self.pattern = self.reshape
            
            def callback(self, pre, post, node_map): 
                # print("mcvcpara14 ..")
                input0 = node_map[self.input0][0]
                input1 = node_map[self.input1][0]
                input2 = node_map[self.input2][0]
                input3 = node_map[self.input3][0]
                input_shape = infer_shape(input0)
                gelulut = node_map[self.gelu0][0].args[0]
                
                reshape0 = relay.reshape(input0, (input_shape[1],input_shape[2],input_shape[3]))
                reshape1 = relay.reshape(input1, (input_shape[1],input_shape[2],input_shape[3]))
                reshape2 = relay.reshape(input2, (input_shape[1],input_shape[2],input_shape[3]))
                reshape3 = relay.reshape(input3, (input_shape[1],input_shape[2],input_shape[3]))
                
                gelu0 = lyn.apu.Sswap(gelulut, reshape0)
                gelu1 = lyn.apu.Sswap(gelulut, reshape1)
                gelu2 = lyn.apu.Sswap(gelulut, reshape2)
                gelu3 = lyn.apu.Sswap(gelulut, reshape3)
                
                reshape0 = relay.reshape(gelu0, (1, input_shape[1],input_shape[2],input_shape[3]))
                reshape1 = relay.reshape(gelu1, (1, input_shape[1],input_shape[2],input_shape[3]))
                reshape2 = relay.reshape(gelu2, (1, input_shape[1],input_shape[2],input_shape[3]))
                reshape3 = relay.reshape(gelu3, (1, input_shape[1],input_shape[2],input_shape[3]))
                
                conv0 = node_map[self.conv0][0]
                weight0 = node_map[self.conv0][0].args[1]
                weight1 = node_map[self.conv1][0].args[1]
                weight2 = node_map[self.conv2][0].args[1]
                weight3 = node_map[self.conv3][0].args[1]
                bias = node_map[self.add][0].args[1]
                
                conv0 = relay.nn.conv2d(reshape0, weight0, conv0.attrs['strides'], conv0.attrs['padding'], conv0.attrs['dilation'], conv0.attrs['groups'],
                                        conv0.attrs['channels'],conv0.attrs['kernel_size'],conv0.attrs['data_layout'],conv0.attrs['kernel_layout'],
                                        conv0.attrs['out_layout'],conv0.attrs['out_dtype'],conv0.attrs['is_depthwise'])
                conv1 = relay.nn.conv2d(reshape1, weight1, conv0.attrs['strides'], conv0.attrs['padding'], conv0.attrs['dilation'], conv0.attrs['groups'],
                                        conv0.attrs['channels'],conv0.attrs['kernel_size'],conv0.attrs['data_layout'],conv0.attrs['kernel_layout'],
                                        conv0.attrs['out_layout'],conv0.attrs['out_dtype'],conv0.attrs['is_depthwise'])
                conv2 = relay.nn.conv2d(reshape2, weight2, conv0.attrs['strides'], conv0.attrs['padding'], conv0.attrs['dilation'], conv0.attrs['groups'],
                                        conv0.attrs['channels'],conv0.attrs['kernel_size'],conv0.attrs['data_layout'],conv0.attrs['kernel_layout'],
                                        conv0.attrs['out_layout'],conv0.attrs['out_dtype'],conv0.attrs['is_depthwise'])
                conv3 = relay.nn.conv2d(reshape3, weight3, conv0.attrs['strides'], conv0.attrs['padding'], conv0.attrs['dilation'], conv0.attrs['groups'],
                                        conv0.attrs['channels'],conv0.attrs['kernel_size'],conv0.attrs['data_layout'],conv0.attrs['kernel_layout'],
                                        conv0.attrs['out_layout'],conv0.attrs['out_dtype'],conv0.attrs['is_depthwise'])
                add = relay.add(conv0, bias)
                add0 = relay.add(add, conv1)
                add1 = relay.add(add0, conv2)
                add2 = relay.add(add1, conv3)
                return add2               
                
                
        class mcvcpara(relay.dataflow_pattern.DFPatternCallback): 
            def __init__(self):
                super(mcvcpara, self).__init__()
                self.input = wildcard()
                self.constant = is_constant()
                
                # self.cast = is_op("cast")(self.input)
                self.reshape1 = is_op("reshape")(self.input)
                self.sswap = is_op("lyn_Sswap")(self.constant, self.reshape1)
                self.reshape2 = is_op("reshape")(self.sswap)
                
                self.pattern = self.reshape2
            
            def callback(self, pre, post, node_map): 
                input = node_map[self.input][0]
                input_shape = infer_shape(input)
                sswap = node_map[self.sswap][0].args[1]
                sswap_shape = infer_shape(sswap)
                const = node_map[self.constant][0]
                # import pdb;pdb.set_trace()
                if len(input_shape) == 4 and len(sswap_shape) == 3 and sswap_shape== input_shape[1:] :
                    # print("mcvcparallel ..")
                    output = lyn.apu.Sswap(const, input)
                    return output
                else:
                    return post
                
        class GeluFit(tvm.relay.ExprMutator):
            def visit_call(self, call):
                if call.op.name == "lyn_Sswap":
                    x = call.args[1]
                    allGeludata = call.args[0]
                    shape = infer_shape(allGeludata)[0]
                    if shape == 65536 and lyn.apu_fit_activation == 1:
                        # print("Gelu2fit..")
                        fit0 = lyn.apu.mfit(x, th0=0, th1=1.8, const0=4.63179900e-01, const1=-1.10752602e-01, const2=-5.12233763e-01, const3=3.76849246e-04, else0=0, else1=0, cfg=10, mask=0x7FFF)
                        fit1 = lyn.apu.mfit(x, th0=1.8, th1=3.7, const0=-1.35182999e-01, const1=1.30633847e-02, const2=4.69514456e-01, const3=-5.48143184e-01, else0=0, else1=0, cfg=10, mask=0x7FFF)
                        fit2 = lyn.apu.mfit(x, th0=0, th1=65504, const0=0, const1=1, const2=0, const3=0, else0=0, else1=0, cfg=8, mask=0xffff)
                        y = fit0 + fit1 + fit2 
                        y = relay.cast(y, 'float32')
                        return self.visit_call(y)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)
            
                
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)   
        func = mcvcpara14().rewrite(func)
        func = mcvcpara().rewrite(func)
        func = GeluFit().visit(func)
        return func