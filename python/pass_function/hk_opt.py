from pass_function.common_pass import *

__all__ = [
    "HkConvSplit",
]
def infer_shape(node):
    if node._checked_type_ is not None:
        shape = node.checked_type.shape
    else:
        shape = relay.frontend.common.infer_shape(node)
    return [int(i) for i in shape]

@function_pass(opt_level=1, required=["InferType"])
class HkConvSplit:
    def __init__(self):
            pass

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class ConvIncSplit(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(ConvIncSplit, self).__init__()
                # Data
                self.input = wildcard()
                self.conv1_weight = is_constant()
                self.conv2_weight = is_constant()
                self.conv3_weight = is_constant()
                self.conv4_weight = is_constant()

                self.add1_args1 = is_constant()
                self.add2_args1 = is_constant()
                self.add3_args1 = is_constant()
                self.add4_args1 = is_constant()

                # Graph
                self.conv2 = is_op("nn.conv2d")(self.input, self.conv2_weight)
                self.add2 = is_op("add")(self.conv2, self.add2_args1)
                self.relu2 = is_op("nn.relu")(self.add2)
                self.conv1 = is_op("nn.conv2d")(self.relu2, self.conv1_weight)
                self.add1 = is_op("add")(self.conv1, self.add1_args1)
                self.relu1 = is_op("nn.relu")(self.add1)
                self.pool1 = is_op("nn.max_pool2d")(self.relu1)

                self.conv4 = is_op("nn.conv2d")(self.pool1, self.conv4_weight)
                self.add4 = is_op("add")(self.conv4, self.add4_args1)
                self.relu4 = is_op("nn.relu")(self.add4)
                self.conv3 = is_op("nn.conv2d")(self.relu4, self.conv3_weight)
                self.add3 = is_op("add")(self.conv3, self.add3_args1)
                self.relu3 = is_op("nn.relu")(self.add3)
                self.pattern = is_op("nn.max_pool2d")(self.relu3)

            def callback(self, pre, post, node_map):
                # import pdb;pdb.set_trace()
                input = node_map[self.input][0]
                pattern = node_map[self.pattern][0]
                if isinstance(input, tvm.relay.expr.Call) and input.op == tvm.relay.op.get("strided_slice"):
                    return pattern
                i_shape = infer_shape(input)
                import numpy as np
                input_size = np.prod(i_shape)*2
                if (input_size<(128*1024)) or (i_shape[2]<=64):
                    return post

                selfpool1 = node_map[self.pool1][0]
                selfpool2 = node_map[self.pattern][0]
                weight1 = node_map[self.conv1_weight][0]
                weight2 = node_map[self.conv2_weight][0]
                weight3 = node_map[self.conv3_weight][0]
                weight4 = node_map[self.conv4_weight][0]
                conv1 = node_map[self.conv1][0]
                conv2 = node_map[self.conv2][0]
                conv3 = node_map[self.conv3][0]
                conv4 = node_map[self.conv4][0]

                selfpool1_shape = infer_shape(selfpool1)
                selfpool2_shape = infer_shape(selfpool2)
                conv1_shape = infer_shape(conv1)
                conv2_shape = infer_shape(conv2)
                conv3_shape = infer_shape(conv3)
                conv4_shape = infer_shape(conv4)

                selfpool1_shape = np.prod(selfpool1_shape)*2
                selfpool2_shape = np.prod(selfpool2_shape)*2
                conv1_size = np.prod(conv1_shape)*2
                conv2_size = np.prod(conv2_shape)*2
                conv3_size = np.prod(conv3_shape)*2
                conv4_size = np.prod(conv4_shape)*2
                max_node_size = max(selfpool1_shape, selfpool2_shape, conv1_size, conv2_size, conv3_size, conv4_size)

                if (max_node_size < 5*1024*1024):
                    return post

                add1_args1 = node_map[self.add1_args1][0]
                add2_args1 = node_map[self.add2_args1][0]
                add3_args1 = node_map[self.add3_args1][0]
                add4_args1 = node_map[self.add4_args1][0]

                def out_shape_deduct(conv_in, out_start_list, out_size_list, is_conv):
                    attrs_in = conv_in.attrs
                    pad = attrs_in['padding']
                    strides = attrs_in['strides']
                    stride_h = strides[0]
                    ksize = [1, 1]
                    if is_conv:
                        ksize = attrs_in['kernel_size']
                    else:
                        ksize = attrs_in['pool_size']
                    dilations = [1, 1]
                    if is_conv:
                        dilations = attrs_in['dilation']

                    kh, kw = ksize # 卷积核kernel

                    pad_top, pad_left, pad_down, pad_right = pad

                    kh_real = (kh - 1) * dilations[0] + 1

                    out_h_slice_num = len(out_start_list)

                    # print("out_h_slice_num", out_h_slice_num)
                    in_h_start_list = [0] * out_h_slice_num
                    in_h_size_list = [0] * out_h_slice_num
                    for out_h_idx in range(out_h_slice_num):
                        # print("out_h_idx", out_h_idx)
                        h_start = (out_h_idx == 0)
                        h_end = (out_h_idx == (out_h_slice_num-1))

                        out_start = out_start_list[out_h_idx]
                        out_size = out_size_list[out_h_idx]
                        # print("out_h_idx 1", out_start, out_size)

                        in_h_start = out_start*stride_h - pad_top
                        in_h_start = max(in_h_start, 0)
                        in_h_size = (out_size-1)*stride_h + kh_real - pad_top*h_start - pad_down*h_end
                        # print("pad_top, pad_down, h_start, h_end", pad_top, pad_down, h_start, h_end)
                        # print("out_h_idx 2", in_h_start, in_h_size)

                        in_h_start_list[out_h_idx] = in_h_start
                        in_h_size_list[out_h_idx] = in_h_size
                    for i in range(len(in_h_start_list)):
                        if isinstance(in_h_start_list[i], tvm.tir.expr.IntImm):
                            in_h_start_list[i] = in_h_start_list[i].value
                    for i in range(len(in_h_size_list)):
                        if isinstance(in_h_size_list[i], tvm.tir.expr.IntImm):
                            in_h_size_list[i] = in_h_size_list[i].value
                    return [in_h_start_list, in_h_size_list]


                out_slice_num = np.ceil(max_node_size/(1024*1024*1.6)).astype(int)
                out_shape = infer_shape(pattern)
                layout_out = pattern.attrs["layout"]
                out_h = out_shape[layout_out.index('H')]
                out_h_slice = out_h//out_slice_num
                out_h_remainder = out_h % out_slice_num

                out_size_list4 = np.ones(out_slice_num).astype(int)*out_h_slice
                for remainder_idx in range(out_h_remainder):
                    out_size_list4[remainder_idx] += 1

                out_start_list4 = np.zeros(out_slice_num).astype(int)
                out_start_list4[1:] = np.cumsum(out_size_list4[:-1])

                in_h_start_list5, in_h_size_list5 = out_shape_deduct(selfpool2, out_start_list4, out_size_list4, False)
                in_h_start_list4, in_h_size_list4 = out_shape_deduct(conv3, in_h_start_list5, in_h_size_list5, True)
                in_h_start_list3, in_h_size_list3 = out_shape_deduct(conv4, in_h_start_list4, in_h_size_list4, True)
                in_h_start_list2, in_h_size_list2 = out_shape_deduct(selfpool1, in_h_start_list3, in_h_size_list3, False)
                in_h_start_list1, in_h_size_list1 = out_shape_deduct(conv1, in_h_start_list2, in_h_size_list2, True)
                in_h_start_list0, in_h_size_list0 = out_shape_deduct(conv2, in_h_start_list1, in_h_size_list1, True)

                for h_size in in_h_size_list0:
                    if h_size <= 0:
                        return post
                in_h_end_list0 = list(map(lambda x, y: x+y, in_h_start_list0 , in_h_size_list0))

                in_shape = infer_shape(input)
                layout_in = conv2.attrs["data_layout"]
                pool_attrs0 = selfpool2.attrs
                pool_attrs1 = selfpool1.attrs
                cast_map = []
                for i in range(out_slice_num):
                    slice_shape_end      = in_shape
                    slice_shape_end[layout_in.index('H')]   = in_h_end_list0[i]
                    slice_shape_start    = [0, 0, 0, 0]
                    slice_shape_start[layout_in.index('H')] = in_h_start_list0[i]
                    cast = relay.strided_slice(input, slice_shape_start, slice_shape_end, strides=[1, 1, 1, 1])
                    cast_map.append(cast)

                pool_1st_map = []
                for i in range(out_slice_num):
                    attrs0 = conv2.attrs
                    new_pad = attrs0['padding']
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv1 = relay.nn.conv2d(cast_map[i], relay.const(weight2.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add0 = relay.add(new_conv1, relay.const(add2_args1.data, 'float32'))
                    new_relu0 = relay.nn.relu(new_add0)

                    attrs0 = conv1.attrs
                    new_pad = attrs0['padding']
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv2 = relay.nn.conv2d(new_relu0, relay.const(weight1.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add1 = relay.add(new_conv2, relay.const(add1_args1.data, 'float32'))
                    new_relu1 = relay.nn.relu(new_add1)


                    pool0 = relay.nn.max_pool2d(new_relu1, pool_size=pool_attrs0['pool_size'],
                    strides=pool_attrs0['strides'], padding=pool_attrs0["padding"],
                    layout=pool_attrs0["layout"], ceil_mode=pool_attrs0["ceil_mode"])

                    attrs0 = conv4.attrs
                    new_pad = attrs0['padding']
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv3 = relay.nn.conv2d(pool0, relay.const(weight4.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add2 = relay.add(new_conv3, relay.const(add4_args1.data, 'float32'))
                    new_relu2 = relay.nn.relu(new_add2)

                    attrs0 = conv3.attrs
                    new_pad = attrs0['padding']
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv3 = relay.nn.conv2d(new_relu2, relay.const(weight3.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add3 = relay.add(new_conv3, relay.const(add3_args1.data, 'float32'))
                    new_relu3 = relay.nn.relu(new_add3)


                    pool1 = relay.nn.max_pool2d(new_relu3, pool_size=pool_attrs1['pool_size'],
                    strides=pool_attrs1['strides'], padding=pool_attrs1["padding"],
                    layout=pool_attrs1["layout"], ceil_mode=pool_attrs1["ceil_mode"])

                    pool_1st_map.append(pool1)


                new_call = relay.concatenate(pool_1st_map, axis=layout_out.index('H'))
                return new_call

                # def make_conv(conv_input, conv_weight, attrs0, add_args1):
                #     new_pad = attrs0['padding']
                #     new_conv0 = relay.nn.conv2d(conv_input[0], conv_weight, strides=attrs0['strides'], padding=[new_pad[0], new_pad[1], 0, new_pad[3]],
                #     dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                #     data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                #     new_conv1 = relay.nn.conv2d(conv_input[1], conv_weight, strides=attrs0['strides'], padding=[0, new_pad[1], 0, new_pad[3]],
                #     dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                #     data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                #     new_conv2 = relay.nn.conv2d(conv_input[2], conv_weight, strides=attrs0['strides'], padding=[0, new_pad[1], 0, new_pad[3]],
                #     dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                #     data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                #     new_conv3 = relay.nn.conv2d(conv_input[3], conv_weight, strides=attrs0['strides'], padding=[0, new_pad[1], new_pad[2], new_pad[3]],
                #     dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                #     data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])

                #     new_conv0 = relay.add(new_conv0, add_args1)
                #     new_conv1 = relay.add(new_conv1, add_args1)
                #     new_conv2 = relay.add(new_conv2, add_args1)
                #     new_conv3 = relay.add(new_conv3, add_args1)

                #     cast0 = relay.nn.relu(new_conv0)
                #     cast1 = relay.nn.relu(new_conv1)
                #     cast2 = relay.nn.relu(new_conv2)
                #     cast3 = relay.nn.relu(new_conv3)
                #     return [cast0, cast1, cast2, cast3]

                # conv_input = [cast0, cast1, cast2, cast3]
                # new_conv1 = make_conv(conv_input, weight2, conv2.attrs, add2_args1)
                # new_conv2 = make_conv(new_conv1, weight1, conv1.attrs, add1_args1)

                # attrs0 = selfpool1.attrs
                # cast0 = relay.nn.max_pool2d(new_conv2[0], pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])
                # cast1 = relay.nn.max_pool2d(new_conv2[1], pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])
                # cast2 = relay.nn.max_pool2d(new_conv2[2], pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])
                # cast3 = relay.nn.max_pool2d(new_conv2[3], pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])

                # conv_input = [cast0, cast1, cast2, cast3]
                # new_conv3 = make_conv(conv_input, weight4, conv4.attrs, add4_args1)
                # new_conv4 = make_conv(new_conv3, weight3, conv3.attrs, add3_args1)
                # attrs0 = selfpool2.attrs
                # cast0 = relay.nn.max_pool2d(new_conv4[0], pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])
                # cast1 = relay.nn.max_pool2d(new_conv4[1], pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])
                # cast2 = relay.nn.max_pool2d(new_conv4[2], pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])
                # cast3 = relay.nn.max_pool2d(new_conv4[3], pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])

                # new_call = relay.concatenate((cast0, cast1, cast2, cast3), axis=2)
                # return new_call

        class ConvIncSplit1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(ConvIncSplit1, self).__init__()
                # Data
                self.input = wildcard()
                self.conv1_weight = is_constant()
                self.conv2_weight = is_constant()
                self.conv3_weight = is_constant()
                self.conv4_weight = is_constant()

                self.add1_args1 = is_constant()
                self.add2_args1 = is_constant()
                self.add3_args1 = is_constant()
                self.add4_args1 = is_constant()

                self.const1 = is_constant()
                self.const2 = is_constant()
                self.const3 = is_constant()
                self.const4 = is_constant()

                # Graph
                self.conv2 = is_op("nn.conv2d")(self.input, self.conv2_weight)
                self.add2 = is_op("lyn_broad_mac")(self.conv2, self.add2_args1, self.const2)
                self.relu2 = is_op("nn.relu")(self.add2)
                self.cast2 = is_op("lyn_cast2")(self.relu2)
                self.conv1 = is_op("nn.conv2d")(self.cast2, self.conv1_weight)
                self.add1 = is_op("lyn_broad_mac")(self.conv1, self.add1_args1, self.const1)
                self.relu1 = is_op("nn.relu")(self.add1)
                self.pool1 = is_op("nn.max_pool2d")(self.relu1)
                self.cast1 = is_op("lyn_cast2")(self.pool1)

                self.conv4 = is_op("nn.conv2d")(self.cast1, self.conv4_weight)
                self.add4 = is_op("lyn_broad_mac")(self.conv4, self.add4_args1, self.const4)
                self.relu4 = is_op("nn.relu")(self.add4)
                self.cast4 = is_op("lyn_cast2")(self.relu4)
                self.conv3 = is_op("nn.conv2d")(self.cast4, self.conv3_weight)
                self.add3 = is_op("lyn_broad_mac")(self.conv3, self.add3_args1, self.const3)
                self.relu3 = is_op("nn.relu")(self.add3)
                self.pattern = is_op("nn.max_pool2d")(self.relu3)

            def callback(self, pre, post, node_map):
                # import pdb;pdb.set_trace()
                input = node_map[self.input][0]
                pattern = node_map[self.pattern][0]
                if isinstance(input, tvm.relay.expr.Call) and input.op == tvm.relay.op.get("strided_slice"):
                    return pattern
                i_shape = infer_shape(input)
                import numpy as np
                import lyngor as lyn
                input_size = np.prod(i_shape)*2
                if (input_size<(128*1024)) or (i_shape[2]<=64):
                    return post

                selfpool1 = node_map[self.pool1][0]
                selfpool2 = node_map[self.pattern][0]
                weight1 = node_map[self.conv1_weight][0]
                weight2 = node_map[self.conv2_weight][0]
                weight3 = node_map[self.conv3_weight][0]
                weight4 = node_map[self.conv4_weight][0]
                conv1 = node_map[self.conv1][0]
                conv2 = node_map[self.conv2][0]
                conv3 = node_map[self.conv3][0]
                conv4 = node_map[self.conv4][0]

                selfpool1_shape = infer_shape(selfpool1)
                selfpool2_shape = infer_shape(selfpool2)
                conv1_shape = infer_shape(conv1)
                conv2_shape = infer_shape(conv2)
                conv3_shape = infer_shape(conv3)
                conv4_shape = infer_shape(conv4)

                selfpool1_shape = np.prod(selfpool1_shape)*2
                selfpool2_shape = np.prod(selfpool2_shape)*2
                conv1_size = np.prod(conv1_shape)*2
                conv2_size = np.prod(conv2_shape)*2
                conv3_size = np.prod(conv3_shape)*2
                conv4_size = np.prod(conv4_shape)*2
                max_node_size = max(selfpool1_shape, selfpool2_shape, conv1_size, conv2_size, conv3_size, conv4_size)

                if (max_node_size < 5*1024*1024):
                    return post

                add1_args1 = node_map[self.add1_args1][0]
                add2_args1 = node_map[self.add2_args1][0]
                add3_args1 = node_map[self.add3_args1][0]
                add4_args1 = node_map[self.add4_args1][0]

                const1 = node_map[self.const1][0]
                const2 = node_map[self.const2][0]
                const3 = node_map[self.const3][0]
                const4 = node_map[self.const4][0]

                def out_shape_deduct(conv_in, out_start_list, out_size_list, is_conv):
                    attrs_in = conv_in.attrs
                    pad = attrs_in['padding']
                    strides = attrs_in['strides']
                    stride_h = strides[0]
                    ksize = [1, 1]
                    if is_conv:
                        ksize = attrs_in['kernel_size']
                    else:
                        ksize = attrs_in['pool_size']
                    dilations = [1, 1]
                    if is_conv:
                        dilations = attrs_in['dilation']

                    kh, kw = ksize # 卷积核kernel

                    pad_top, pad_left, pad_down, pad_right = pad

                    kh_real = (kh - 1) * dilations[0] + 1

                    out_h_slice_num = len(out_start_list)

                    # print("out_h_slice_num", out_h_slice_num)
                    in_h_start_list = [0] * out_h_slice_num
                    in_h_size_list = [0] * out_h_slice_num
                    for out_h_idx in range(out_h_slice_num):
                        # print("out_h_idx", out_h_idx)
                        h_start = (out_h_idx == 0)
                        h_end = (out_h_idx == (out_h_slice_num-1))

                        out_start = out_start_list[out_h_idx]
                        out_size = out_size_list[out_h_idx]
                        # print("out_h_idx 1", out_start, out_size)

                        in_h_start = out_start*stride_h - pad_top
                        in_h_start = max(in_h_start, 0)
                        in_h_size = (out_size-1)*stride_h + kh_real - pad_top*h_start - pad_down*h_end
                        # print("pad_top, pad_down, h_start, h_end", pad_top, pad_down, h_start, h_end)
                        # print("out_h_idx 2", in_h_start, in_h_size)

                        in_h_start_list[out_h_idx] = in_h_start
                        in_h_size_list[out_h_idx] = in_h_size
                    for i in range(len(in_h_start_list)):
                        if isinstance(in_h_start_list[i], tvm.tir.expr.IntImm):
                            in_h_start_list[i] = in_h_start_list[i].value
                    for i in range(len(in_h_size_list)):
                        if isinstance(in_h_size_list[i], tvm.tir.expr.IntImm):
                            in_h_size_list[i] = in_h_size_list[i].value
                    return [in_h_start_list, in_h_size_list]


                out_slice_num = np.ceil(max_node_size/(1024*1024*1.6)).astype(int)
                out_shape = infer_shape(pattern)
                layout_out = pattern.attrs["layout"]
                out_h = out_shape[layout_out.index('H')]
                out_h_slice = out_h//out_slice_num
                out_h_remainder = out_h % out_slice_num

                out_size_list4 = np.ones(out_slice_num).astype(int)*out_h_slice
                for remainder_idx in range(out_h_remainder):
                    out_size_list4[remainder_idx] += 1

                out_start_list4 = np.zeros(out_slice_num).astype(int)
                out_start_list4[1:] = np.cumsum(out_size_list4[:-1])

                in_h_start_list5, in_h_size_list5 = out_shape_deduct(selfpool2, out_start_list4, out_size_list4, False)
                in_h_start_list4, in_h_size_list4 = out_shape_deduct(conv3, in_h_start_list5, in_h_size_list5, True)
                in_h_start_list3, in_h_size_list3 = out_shape_deduct(conv4, in_h_start_list4, in_h_size_list4, True)
                in_h_start_list2, in_h_size_list2 = out_shape_deduct(selfpool1, in_h_start_list3, in_h_size_list3, False)
                in_h_start_list1, in_h_size_list1 = out_shape_deduct(conv1, in_h_start_list2, in_h_size_list2, True)
                in_h_start_list0, in_h_size_list0 = out_shape_deduct(conv2, in_h_start_list1, in_h_size_list1, True)

                for h_size in in_h_size_list0:
                    if h_size <= 0:
                        return post
                in_h_end_list0 = list(map(lambda x, y: x+y, in_h_start_list0 , in_h_size_list0))

                in_shape = infer_shape(input)
                layout_in = conv2.attrs["data_layout"]
                pool_attrs0 = selfpool2.attrs
                pool_attrs1 = selfpool1.attrs
                cast_map = []
                for i in range(out_slice_num):
                    slice_shape_end      = in_shape
                    slice_shape_end[layout_in.index('H')]   = in_h_end_list0[i]
                    slice_shape_start    = [0, 0, 0, 0]
                    slice_shape_start[layout_in.index('H')] = in_h_start_list0[i]
                    cast = relay.strided_slice(input, slice_shape_start, slice_shape_end, strides=[1, 1, 1, 1])
                    cast_map.append(cast)

                pool_1st_map = []
                for i in range(out_slice_num):
                    attrs0 = conv2.attrs
                    new_pad = attrs0['padding']
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv1 = relay.nn.conv2d(cast_map[i], relay.const(weight2.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add0 = relay.multiply(new_conv1, relay.const(add2_args1.data, 'float32'))
                    new_add0 = relay.add(new_add0, relay.const(const2.data, 'float32'))
                    new_relu0 = relay.cast(relay.nn.relu(new_add0), dtype="int8")

                    attrs0 = conv1.attrs
                    new_pad = attrs0['padding']
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv2 = relay.nn.conv2d(new_relu0, relay.const(weight1.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add1 = relay.add(relay.multiply(new_conv2, relay.const(add1_args1.data, 'float32')), relay.const(const1.data, 'float32'))
                    new_relu1 = relay.nn.relu(new_add1)


                    pool0 = relay.nn.max_pool2d(new_relu1, pool_size=pool_attrs0['pool_size'],
                    strides=pool_attrs0['strides'], padding=pool_attrs0["padding"],
                    layout=pool_attrs0["layout"], ceil_mode=pool_attrs0["ceil_mode"])
                    pool0 = relay.cast(pool0, dtype="int8")

                    attrs0 = conv4.attrs
                    new_pad = attrs0['padding']
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv3 = relay.nn.conv2d(pool0, relay.const(weight4.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add2 = relay.add(relay.multiply(new_conv3, relay.const(add4_args1.data, 'float32')), relay.const(const4.data, 'float32'))
                    new_relu2 = relay.cast(relay.nn.relu(new_add2), dtype="int8")

                    attrs0 = conv3.attrs
                    new_pad = attrs0['padding']
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv3 = relay.nn.conv2d(new_relu2, relay.const(weight3.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add3 = relay.add(relay.multiply(new_conv3, relay.const(add3_args1.data, 'float32')), relay.const(const3.data, 'float32'))
                    new_relu3 = relay.nn.relu(new_add3)


                    pool1 = relay.nn.max_pool2d(new_relu3, pool_size=pool_attrs1['pool_size'],
                    strides=pool_attrs1['strides'], padding=pool_attrs1["padding"],
                    layout=pool_attrs1["layout"], ceil_mode=pool_attrs1["ceil_mode"])

                    pool_1st_map.append(pool1)


                new_call = relay.concatenate(pool_1st_map, axis=layout_out.index('H'))
                return new_call

        class inceptionConvHsplit1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(inceptionConvHsplit1, self).__init__()
                # Data
                self.input = wildcard()
                self.conv_weight = is_constant()
                self.conv2_weight = is_constant()

                self.add_args1 = is_constant()
                self.add2_args1 = is_constant()
                # Graph
                self.conv = is_op("nn.conv2d")(self.input, self.conv_weight)
                self.add = is_op("add")(self.conv, self.add_args1)
                self.relu = is_op("nn.relu")(self.add)
                self.pool = is_op("nn.max_pool2d")(self.relu)
                self.conv2 = is_op("nn.conv2d")(self.relu, self.conv2_weight)
                self.add2 = is_op("add")(self.conv2, self.add2_args1)
                self.relu2 = is_op("nn.relu")(self.add2)
                self.tuple = is_tuple([self.pool, self.relu2])
                self.pattern = is_op("concatenate")(self.tuple)


            def callback(self, pre, post, node_map):
                input = node_map[self.input][0]
                conv = node_map[self.conv][0]
                conv2 = node_map[self.conv2][0]
                selfpool1 = node_map[self.pool][0]
                conv_weight = node_map[self.conv_weight][0]
                conv2_weight = node_map[self.conv2_weight][0]

                add_args1 = node_map[self.add_args1][0]
                add2_args1 = node_map[self.add2_args1][0]

                def out_shape_deduct(conv_in, out_start_list, out_size_list):
                    attrs_in = conv_in.attrs
                    pad = attrs_in['padding']
                    strides = attrs_in['strides']
                    stride_h = strides[0]
                    ksize = attrs_in['kernel_size']
                    dilations = attrs_in['dilation']

                    kh, kw = ksize # 卷积核kernel

                    pad_top, pad_left, pad_down, pad_right = pad

                    kh_real = (kh - 1) * dilations[0] + 1

                    out_h_slice_num = len(out_start_list)

                    in_h_start_list = [0] * out_h_slice_num
                    in_h_size_list = [0] * out_h_slice_num
                    for out_h_idx in range(out_h_slice_num):
                        h_start = (out_h_idx == 0)
                        h_end = (out_h_idx == (out_h_slice_num-1))

                        out_start = out_start_list[out_h_idx]
                        out_size = out_size_list[out_h_idx]

                        in_h_start = out_start*stride_h - pad_top
                        in_h_start = max(in_h_start, 0)
                        in_h_size = (out_size-1)*stride_h + kh_real - pad_top*h_start - pad_down*h_end

                        in_h_start_list[out_h_idx] = in_h_start
                        in_h_size_list[out_h_idx] = in_h_size
                    for i in range(len(in_h_start_list)):
                        if isinstance(in_h_start_list[i], tvm.tir.expr.IntImm):
                            in_h_start_list[i] = in_h_start_list[i].value
                    for i in range(len(in_h_size_list)):
                        if isinstance(in_h_size_list[i], tvm.tir.expr.IntImm):
                            in_h_size_list[i] = in_h_size_list[i].value
                    return [in_h_start_list, in_h_size_list]

                import numpy as np
                # out_slice_num =2
                in_shape = infer_shape(input)
                out_shape = infer_shape(conv2)
                out_shape_1st = infer_shape(conv)
                conv1_size = np.prod(out_shape)*2
                conv_size = np.prod(out_shape_1st)*2
                max_node_size = max(conv_size, conv1_size)
                # import pdb;pdb.set_trace()
                input_size = np.prod(in_shape)*2

                if (input_size<(1.2*1024*1024)) or (in_shape[2]<=64):
                    return post

                out_slice_num = np.ceil(max_node_size/(1024*1024*1.6)).astype(int)
                layout_out = conv2.attrs["data_layout"]
                out_h = out_shape[layout_out.index('H')]
                out_h_slice = np.ceil(out_h/out_slice_num).astype(int)
                out_h_slice_last = out_h - (out_slice_num - 1)*out_h_slice

                out_size_list4 = np.ones(out_slice_num).astype(int)*out_h_slice
                out_size_list4[-1] = out_h_slice_last

                out_start_list4 = np.zeros(out_slice_num).astype(int)
                out_start_list4[1:] = np.cumsum(out_size_list4[:-1])

                in_h_start_list4, in_h_size_list4 = out_shape_deduct(conv2, out_start_list4, out_size_list4)

                in_h_start_list, in_h_size_list = out_shape_deduct(conv, in_h_start_list4, in_h_size_list4)

                in_h_end_list = list(map(lambda x, y: x+y, in_h_start_list , in_h_size_list))

                attrs0 = conv.attrs
                pool_attrs0 = selfpool1.attrs
                new_pad = attrs0['padding']
                layout_in = conv.attrs["data_layout"]
                cast_map = []
                for i in range(out_slice_num):
                    slice_shape_end      = in_shape
                    slice_shape_end[layout_in.index('H')]   = in_h_end_list[i]
                    slice_shape_start    = [0, 0, 0, 0]
                    slice_shape_start[layout_in.index('H')] = in_h_start_list[i]
                    cast = relay.strided_slice(input, slice_shape_start, slice_shape_end, strides=[1, 1, 1, 1])
                    cast_map.append(cast)

                pool_1st_map = []
                relu_1st_map = []
                for i in range(out_slice_num):
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv1 = relay.nn.conv2d(cast_map[i], relay.const(conv_weight.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add0 = relay.add(new_conv1, relay.const(add_args1.data, 'float32'))
                    new_relu0 = relay.nn.relu(new_add0)
                    pool0 = relay.nn.max_pool2d(new_relu0, pool_size=pool_attrs0['pool_size'],
                    strides=pool_attrs0['strides'], padding=pool_attrs0["padding"],
                    layout=pool_attrs0["layout"], ceil_mode=pool_attrs0["ceil_mode"])

                    relu_1st_map.append(new_relu0)
                    pool_1st_map.append(pool0)

                attrs0 = conv2.attrs
                new_pad = attrs0['padding']
                concat_map = []
                for i in range(out_slice_num):
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv0 = relay.nn.conv2d(relu_1st_map[i], relay.const(conv2_weight.data, 'float32'), strides=attrs0['strides'], padding=[new_pad[0], new_pad[1], 0, new_pad[3]],
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_conv0_shape = infer_shape(new_conv0)
                    pool0_shape = infer_shape(pool_1st_map[i])
                    if pool0_shape[1:3]!=new_conv0_shape[1:3]:
                        return post
                    new_add0 = relay.add(new_conv0, relay.const(add2_args1.data, 'float32'))
                    new_relu0 = relay.nn.relu(new_add0)
                    new_concat0 = relay.concatenate((pool_1st_map[i], new_relu0), axis=3)
                    concat_map.append(new_concat0)


                new_call = relay.concatenate(concat_map, axis=layout_out.index('H'))
                return new_call

        class inceptionConvHsplit(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(inceptionConvHsplit, self).__init__()
                # Data
                self.input = wildcard()
                self.conv_weight = is_constant()
                self.conv2_weight = is_constant()

                self.add_args1 = is_constant()
                self.add2_args1 = is_constant()
                # Graph
                self.conv = is_op("nn.conv2d")(self.input, self.conv_weight)
                self.add = is_op("add")(self.conv, self.add_args1)
                self.relu = is_op("nn.relu")(self.add)
                self.pool = is_op("nn.max_pool2d")(self.relu)
                self.conv2 = is_op("nn.conv2d")(self.relu, self.conv2_weight)
                self.add2 = is_op("add")(self.conv2, self.add2_args1)
                self.relu2 = is_op("nn.relu")(self.add2)
                self.tuple = is_tuple([self.pool, self.relu2])
                self.pattern = is_op("concatenate")(self.tuple)


            def callback(self, pre, post, node_map):
                input = node_map[self.input][0]
                conv = node_map[self.conv][0]
                conv2 = node_map[self.conv2][0]
                selfpool1 = node_map[self.pool][0]
                conv_weight = node_map[self.conv_weight][0]
                conv2_weight = node_map[self.conv2_weight][0]

                add_args1 = node_map[self.add_args1][0]
                add2_args1 = node_map[self.add2_args1][0]

                def out_shape_deduct(conv_in, out_start_list, out_size_list):
                    attrs_in = conv_in.attrs
                    pad = attrs_in['padding']
                    strides = attrs_in['strides']
                    stride_h = strides[0]
                    ksize = attrs_in['kernel_size']
                    dilations = attrs_in['dilation']

                    kh, kw = ksize # 卷积核kernel

                    pad_top, pad_left, pad_down, pad_right = pad

                    kh_real = (kh - 1) * dilations[0] + 1

                    out_h_slice_num = len(out_start_list)

                    in_h_start_list = [0] * out_h_slice_num
                    in_h_size_list = [0] * out_h_slice_num
                    for out_h_idx in range(out_h_slice_num):
                        h_start = (out_h_idx == 0)
                        h_end = (out_h_idx == (out_h_slice_num-1))

                        out_start = out_start_list[out_h_idx]
                        out_size = out_size_list[out_h_idx]

                        in_h_start = out_start*stride_h - pad_top
                        in_h_start = max(in_h_start, 0)
                        in_h_size = (out_size-1)*stride_h + kh_real - pad_top*h_start - pad_down*h_end

                        in_h_start_list[out_h_idx] = in_h_start
                        in_h_size_list[out_h_idx] = in_h_size
                    for i in range(len(in_h_start_list)):
                        if isinstance(in_h_start_list[i], tvm.tir.expr.IntImm):
                            in_h_start_list[i] = in_h_start_list[i].value
                    for i in range(len(in_h_size_list)):
                        if isinstance(in_h_size_list[i], tvm.tir.expr.IntImm):
                            in_h_size_list[i] = in_h_size_list[i].value
                    return [in_h_start_list, in_h_size_list]

                import numpy as np
                # out_slice_num =2
                in_shape = infer_shape(input)
                out_shape = infer_shape(conv2)
                out_shape_1st = infer_shape(conv)
                conv1_size = np.prod(out_shape)*2
                conv_size = np.prod(out_shape_1st)*2
                max_node_size = max(conv_size, conv1_size)
                # import pdb;pdb.set_trace()
                input_size = np.prod(in_shape)*2

                if (input_size<(1.2*1024*1024)) or (in_shape[2]<=64):
                    return post

                out_slice_num = np.ceil(max_node_size/(1024*1024*1.6)).astype(int)
                layout_out = conv2.attrs["data_layout"]
                out_h = out_shape[layout_out.index('H')]
                out_h_slice = np.ceil(out_h/out_slice_num).astype(int)
                out_h_slice_last = out_h - (out_slice_num - 1)*out_h_slice

                out_size_list4 = np.ones(out_slice_num).astype(int)*out_h_slice
                out_size_list4[-1] = out_h_slice_last

                out_start_list4 = np.zeros(out_slice_num).astype(int)
                out_start_list4[1:] = np.cumsum(out_size_list4[:-1])

                in_h_start_list4, in_h_size_list4 = out_shape_deduct(conv2, out_start_list4, out_size_list4)

                in_h_start_list, in_h_size_list = out_shape_deduct(conv, in_h_start_list4, in_h_size_list4)

                in_h_end_list = list(map(lambda x, y: x+y, in_h_start_list , in_h_size_list))

                attrs0 = conv.attrs
                pool_attrs0 = selfpool1.attrs
                new_pad = attrs0['padding']
                layout_in = conv.attrs["data_layout"]
                cast_map = []
                for i in range(out_slice_num):
                    slice_shape_end      = in_shape
                    slice_shape_end[layout_in.index('H')]   = in_h_end_list[i]
                    slice_shape_start    = [0, 0, 0, 0]
                    slice_shape_start[layout_in.index('H')] = in_h_start_list[i]
                    cast = relay.strided_slice(input, slice_shape_start, slice_shape_end, strides=[1, 1, 1, 1])
                    cast_map.append(cast)

                pool_1st_map = []
                relu_1st_map = []
                for i in range(out_slice_num):
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv1 = relay.nn.conv2d(cast_map[i], conv_weight, strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add0 = relay.add(new_conv1, add_args1)
                    new_relu0 = relay.nn.relu(new_add0)
                    pool0 = relay.nn.max_pool2d(new_relu0, pool_size=pool_attrs0['pool_size'],
                    strides=pool_attrs0['strides'], padding=pool_attrs0["padding"],
                    layout=pool_attrs0["layout"], ceil_mode=pool_attrs0["ceil_mode"])

                    relu_1st_map.append(new_relu0)
                    pool_1st_map.append(pool0)

                attrs0 = conv2.attrs
                new_pad = attrs0['padding']
                concat_map   = []
                for i in range(out_slice_num):
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv0 = relay.nn.conv2d(relu_1st_map[i], conv2_weight, strides=attrs0['strides'], padding=[new_pad[0], new_pad[1], 0, new_pad[3]],
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_conv0_shape = infer_shape(new_conv0)
                    pool0_shape = infer_shape(pool_1st_map[i])
                    if pool0_shape[-2:]!=new_conv0_shape[-2:]:
                        return post
                    new_add0 = relay.add(new_conv0, add2_args1)
                    new_relu0 = relay.nn.relu(new_add0)
                    new_concat0 = relay.concatenate((pool_1st_map[i], new_relu0), axis=1)
                    concat_map.append(new_concat0)


                new_call = relay.concatenate(concat_map, axis=layout_out.index('H'))
                return new_call

                # # cast0 = relay.strided_slice(input, [0, 0, 0, 0], [1, 32, 76, 147], strides=[1, 1, 1, 1])
                # # cast1 = relay.strided_slice(input, [0, 0, 73, 0], [1, 32, 147, 147], strides=[1, 1, 1, 1])

                # attrs0 = conv.attrs
                # new_pad = attrs0['padding']
                # new_conv0 = relay.nn.conv2d(cast0, conv_weight, strides=attrs0['strides'], padding=[new_pad[0], new_pad[1], 0, new_pad[3]],
                # dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                # data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                # new_conv1 = relay.nn.conv2d(cast1, conv_weight, strides=attrs0['strides'], padding=[0, new_pad[1], new_pad[2], new_pad[3]],
                # dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                # data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                # new_add0 = relay.add(new_conv0, add_args1)
                # new_add1 = relay.add(new_conv1, add_args1)
                # new_relu0 = relay.nn.relu(new_add0)
                # new_relu1 = relay.nn.relu(new_add1)
                # attrs0 = selfpool1.attrs
                # cast0 = relay.nn.max_pool2d(new_relu0, pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])
                # cast1 = relay.nn.max_pool2d(new_relu1, pool_size=attrs0['pool_size'],
                # strides=attrs0['strides'], padding=attrs0["padding"],
                # layout=attrs0["layout"], ceil_mode=attrs0["ceil_mode"])

                # attrs0 = conv2.attrs
                # new_pad = attrs0['padding']
                # new_conv0 = relay.nn.conv2d(new_relu0, conv2_weight, strides=attrs0['strides'], padding=[new_pad[0], new_pad[1], 0, new_pad[3]],
                # dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                # data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                # new_conv1 = relay.nn.conv2d(new_relu1, conv2_weight, strides=attrs0['strides'], padding=[0, new_pad[1], new_pad[2], new_pad[3]],
                # dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                # data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                # new_add0 = relay.add(new_conv0, add2_args1)
                # new_add1 = relay.add(new_conv1, add2_args1)
                # new_relu0 = relay.nn.relu(new_add0)
                # new_relu1 = relay.nn.relu(new_add1)
                # new_concat0 = relay.concatenate((cast0, new_relu0), axis=1)
                # new_concat1 = relay.concatenate((cast1, new_relu1), axis=1)
                # new_call = relay.concatenate((new_concat0, new_concat1), axis=2)
                # return new_call

        class inceptionConvConcat(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(inceptionConvConcat, self).__init__()
                # Data
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.weight = is_constant()
                self.add_args1 = is_constant()

                # Graph
                self.inputs = is_tuple([self.input1, self.input2])
                self.concat = is_op("concatenate")(self.inputs)
                self.conv = is_op("nn.conv2d")(self.concat, self.weight)
                self.add = is_op("add")(self.conv, self.add_args1)
                self.relu = is_op("nn.relu")(self.add)
                self.pool = is_op("nn.max_pool2d")(self.concat)
                self.tuple = is_tuple([self.relu, self.pool])
                self.pattern = is_op("concatenate")(self.tuple)

            def callback(self, pre, post, node_map):
                input1 = node_map[self.input1][0]
                input2 = node_map[self.input2][0]
                conv = node_map[self.conv][0]
                pool = node_map[self.pool][0]
                pattern = node_map[self.pattern][0]
                # import pdb;pdb.set_trace()

                concat = node_map[self.concat][0]
                if concat.attrs['axis']!=1 or pattern.attrs['axis']!=1:
                    return post
                weight = node_map[self.weight][0]
                add_args1 = node_map[self.add_args1][0]

                concat_shape = infer_shape(concat)
                concat1_shape = infer_shape(pattern)
                conv_shape = infer_shape(conv)
                pool_shape = infer_shape(pool)
                concat_size = np.prod(concat_shape)*2
                concat1_size = np.prod(concat1_shape)*2
                conv_size = np.prod(conv_shape)*2
                pool_size = np.prod(pool_shape)*2

                # if relay.frontend.common.infer_shape(concat) != (1, 192, 71, 71):
                #     return post
                # if relay.frontend.common.infer_shape(pattern) != (1, 384, 35, 35):
                #     return post
                if concat_size<1.6*1024*1024 and concat1_size<1.6*1024*1024 and conv_size<1.6*1024*1024 and pool_size<1.6*1024*1024:
                    return post

                new_poo1 = RelayOpCloner.cloneAndCallOp(pool, input1)
                new_poo2 = RelayOpCloner.cloneAndCallOp(pool, input2)
                new_weight = relay.split(conv.args[1], 2, axis=1)
                new_conv1 = RelayOpCloner.cloneAndCallOp(conv, input1, new_weight[0])
                new_conv2 = RelayOpCloner.cloneAndCallOp(conv, input2, new_weight[1])
                new_conv = relay.add(new_conv1, new_conv2)
                new_add = relay.add(new_conv, add_args1)
                new_relu = relay.nn.relu(new_add)
                new_input = [new_relu, new_poo1, new_poo2]
                new_call = relay.concatenate(new_input, axis=1)
                return new_call

        class inceptionConvConcat1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(inceptionConvConcat1, self).__init__()
                # Data
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.weight = is_constant()
                self.add_args1 = is_constant()

                # Graph
                self.inputs = is_tuple([self.input1, self.input2])
                self.concat = is_op("concatenate")(self.inputs)
                self.conv = is_op("nn.conv2d")(self.concat, self.weight)
                self.add = is_op("add")(self.conv, self.add_args1)
                self.relu = is_op("nn.relu")(self.add)
                self.pool = is_op("nn.max_pool2d")(self.input1)
                self.pool1 = is_op("nn.max_pool2d")(self.input2)
                self.concat1 = is_op("concatenate")(is_tuple([self.pool, self.pool1]))
                self.tuple = is_tuple([self.relu, self.concat1])
                self.pattern = is_op("concatenate")(self.tuple)

            def callback(self, pre, post, node_map):
                input1 = node_map[self.input1][0]
                input2 = node_map[self.input2][0]
                conv = node_map[self.conv][0]
                pool = node_map[self.pool][0]
                pool1 = node_map[self.pool1][0]
                pattern = node_map[self.pattern][0]
                # import pdb;pdb.set_trace()

                concat = node_map[self.concat][0]
                weight = node_map[self.weight][0]
                add_args1 = node_map[self.add_args1][0]

                concat_shape = infer_shape(concat)
                concat1_shape = infer_shape(pattern)
                conv_shape = infer_shape(conv)
                pool_shape = infer_shape(pool)
                concat_size = np.prod(concat_shape)*2
                concat1_size = np.prod(concat1_shape)*2
                conv_size = np.prod(conv_shape)*2
                pool_size = np.prod(pool_shape)*2

                # if relay.frontend.common.infer_shape(concat) != (1, 192, 71, 71):
                #     return post
                # if relay.frontend.common.infer_shape(pattern) != (1, 384, 35, 35):
                #     return post
                if concat_size<1.6*1024*1024 and concat1_size<1.6*1024*1024 and conv_size<1.6*1024*1024 and pool_size<1.6*1024*1024:
                    return post

                new_poo1 = RelayOpCloner.cloneAndCallOp(pool, input1)
                new_poo2 = RelayOpCloner.cloneAndCallOp(pool1, input2)
                new_weight = relay.split(conv.args[1], 2, axis=3)
                new_conv1 = RelayOpCloner.cloneAndCallOp(conv, input1, new_weight[0])
                new_conv2 = RelayOpCloner.cloneAndCallOp(conv, input2, new_weight[1])
                new_conv = relay.add(new_conv1, new_conv2)
                new_add = relay.add(new_conv, add_args1)
                new_relu = relay.nn.relu(new_add)
                new_input = [new_relu, new_poo1, new_poo2]
                new_call = relay.concatenate(new_input, axis=3)
                return new_call

        class inceptionConvHsplit2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(inceptionConvHsplit2, self).__init__()
                # Data
                self.input = wildcard()
                self.conv_weight = is_constant()
                self.conv2_weight = is_constant()

                self.add_args1 = is_constant()
                self.add_args2 = is_constant()
                self.add2_args1 = is_constant()
                self.add2_args2 = is_constant()

                self.mul_args = is_constant()
                # Graph
                self.conv = is_op("nn.conv2d")(self.input, self.conv_weight)
                self.add = is_op("lyn_broad_mac")(self.conv, self.add_args1, self.add_args2)
                self.relu = is_op("nn.relu")(self.add)
                self.pool = is_op("nn.max_pool2d")(self.relu)

                self.mul = is_op('multiply')(self.relu, self.mul_args)
                self.lyn_cast = is_op('lyn_cast2')(self.mul)
                self.conv2 = is_op("nn.conv2d")(self.lyn_cast, self.conv2_weight)
                self.add2 = is_op("lyn_broad_mac")(self.conv2, self.add2_args1, self.add2_args2)
                self.relu2 = is_op("nn.relu")(self.add2)
                self.tuple = is_tuple([self.pool, self.relu2])
                self.pattern = is_op("concatenate")(self.tuple)


            def callback(self, pre, post, node_map):
                input = node_map[self.input][0]
                conv = node_map[self.conv][0]
                conv2 = node_map[self.conv2][0]
                selfpool1 = node_map[self.pool][0]
                conv_weight = node_map[self.conv_weight][0]
                conv2_weight = node_map[self.conv2_weight][0]
                cast2 = node_map[self.lyn_cast][0]

                add_args1 = node_map[self.add_args1][0]
                add_args2 = node_map[self.add_args2][0]
                add2_args1 = node_map[self.add2_args1][0]
                add2_args2 = node_map[self.add2_args2][0]
                mul_args = node_map[self.mul_args][0]


                def out_shape_deduct(conv_in, out_start_list, out_size_list):
                    attrs_in = conv_in.attrs
                    pad = attrs_in['padding']
                    strides = attrs_in['strides']
                    stride_h = strides[0]
                    ksize = attrs_in['kernel_size']
                    dilations = attrs_in['dilation']

                    kh, kw = ksize # 卷积核kernel

                    pad_top, pad_left, pad_down, pad_right = pad

                    kh_real = (kh - 1) * dilations[0] + 1

                    out_h_slice_num = len(out_start_list)

                    in_h_start_list = [0] * out_h_slice_num
                    in_h_size_list = [0] * out_h_slice_num
                    for out_h_idx in range(out_h_slice_num):
                        h_start = (out_h_idx == 0)
                        h_end = (out_h_idx == (out_h_slice_num-1))

                        out_start = out_start_list[out_h_idx]
                        out_size = out_size_list[out_h_idx]

                        in_h_start = out_start*stride_h - pad_top
                        in_h_start = max(in_h_start, 0)
                        in_h_size = (out_size-1)*stride_h + kh_real - pad_top*h_start - pad_down*h_end

                        in_h_start_list[out_h_idx] = in_h_start
                        in_h_size_list[out_h_idx] = in_h_size
                    for i in range(len(in_h_start_list)):
                        if isinstance(in_h_start_list[i], tvm.tir.expr.IntImm):
                            in_h_start_list[i] = in_h_start_list[i].value
                    for i in range(len(in_h_size_list)):
                        if isinstance(in_h_size_list[i], tvm.tir.expr.IntImm):
                            in_h_size_list[i] = in_h_size_list[i].value
                    return [in_h_start_list, in_h_size_list]

                import numpy as np
                import lyngor as lyn
                # out_slice_num =2
                in_shape = infer_shape(input)
                out_shape = infer_shape(conv2)
                out_shape_1st = infer_shape(conv)
                conv1_size = np.prod(out_shape)*2
                conv_size = np.prod(out_shape_1st)*2
                max_node_size = max(conv_size, conv1_size)
                # import pdb;pdb.set_trace()
                input_size = np.prod(in_shape)*2

                if (input_size<(1.2*1024*1024)) or (in_shape[2]<=64):
                    return post

                out_slice_num = np.ceil(max_node_size/(1024*1024*1.6)).astype(int)
                layout_out = conv2.attrs["data_layout"]
                out_h = out_shape[layout_out.index('H')]
                out_h_slice = np.ceil(out_h/out_slice_num).astype(int)
                out_h_slice_last = out_h - (out_slice_num - 1)*out_h_slice

                out_size_list4 = np.ones(out_slice_num).astype(int)*out_h_slice
                out_size_list4[-1] = out_h_slice_last

                out_start_list4 = np.zeros(out_slice_num).astype(int)
                out_start_list4[1:] = np.cumsum(out_size_list4[:-1])

                in_h_start_list4, in_h_size_list4 = out_shape_deduct(conv2, out_start_list4, out_size_list4)

                in_h_start_list, in_h_size_list = out_shape_deduct(conv, in_h_start_list4, in_h_size_list4)

                in_h_end_list = list(map(lambda x, y: x+y, in_h_start_list , in_h_size_list))

                attrs0 = conv.attrs
                pool_attrs0 = selfpool1.attrs
                new_pad = attrs0['padding']
                layout_in = conv.attrs["data_layout"]
                cast_map = []
                for i in range(out_slice_num):
                    slice_shape_end      = in_shape
                    slice_shape_end[layout_in.index('H')]   = in_h_end_list[i]
                    slice_shape_start    = [0, 0, 0, 0]
                    slice_shape_start[layout_in.index('H')] = in_h_start_list[i]
                    cast = relay.strided_slice(input, slice_shape_start, slice_shape_end, strides=[1, 1, 1, 1])
                    cast_map.append(cast)

                pool_1st_map = []
                relu_1st_map = []
                for i in range(out_slice_num):
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv1 = relay.nn.conv2d(cast_map[i], relay.const(conv_weight.data, 'float32'), strides=attrs0['strides'], padding=padding_new,
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_add0 = lyn.op.apu.broad_mac(new_conv1, relay.const(add_args1.data, 'float32'), relay.const(add_args2.data, 'float32'))
                    new_relu0 = relay.nn.relu(new_add0)
                    pool0 = relay.nn.max_pool2d(new_relu0, pool_size=pool_attrs0['pool_size'],
                    strides=pool_attrs0['strides'], padding=pool_attrs0["padding"],
                    layout=pool_attrs0["layout"], ceil_mode=pool_attrs0["ceil_mode"])
                    new_mul0 = relay.multiply(new_relu0, relay.const(mul_args.data, 'float32'))
                    new_cast0 = lyn.apu.cast2(new_mul0, dtype='int8')

                    relu_1st_map.append(new_cast0)
                    pool_1st_map.append(pool0)

                attrs0 = conv2.attrs
                new_pad = attrs0['padding']
                concat_map = []
                for i in range(out_slice_num):
                    padding_new = [0, new_pad[1], 0, new_pad[3]]
                    if i==0:
                        padding_new = [new_pad[0], new_pad[1], 0, new_pad[3]]
                    elif i==out_slice_num-1:
                        padding_new = [0, new_pad[1], new_pad[2], new_pad[3]]

                    new_conv0 = relay.nn.conv2d(relu_1st_map[i], relay.const(conv2_weight.data, 'float32'), strides=attrs0['strides'], padding=[new_pad[0], new_pad[1], 0, new_pad[3]],
                    dilation=attrs0['dilation'], groups=attrs0['groups'], kernel_size=attrs0['kernel_size'], channels=attrs0['channels'],
                    data_layout=attrs0['data_layout'], kernel_layout=attrs0['kernel_layout'], out_layout=attrs0['out_layout'], out_dtype=attrs0['out_dtype'])
                    new_conv0_shape = infer_shape(new_conv0)
                    pool0_shape = infer_shape(pool_1st_map[i])
                    if pool0_shape[1:3]!=new_conv0_shape[1:3]:
                        return post
                    new_add0 = lyn.op.apu.broad_mac(new_conv0, relay.const(add2_args1.data, 'float32'), relay.const(add2_args2.data, 'float32'))
                    new_relu0 = relay.nn.relu(new_add0)
                    new_concat0 = relay.concatenate((pool_1st_map[i], new_relu0), axis=3)
                    concat_map.append(new_concat0)


                new_call = relay.concatenate(concat_map, axis=layout_out.index('H'))
                return new_call


        # vgg16:
        func = ConvIncSplit().rewrite(func)
        func = ConvIncSplit1().rewrite(func)
        # inceptionv4
        func = inceptionConvHsplit().rewrite(func)
        func = inceptionConvHsplit1().rewrite(func)
        func = inceptionConvHsplit2().rewrite(func)
        func = inceptionConvConcat().rewrite(func)
        func = inceptionConvConcat1().rewrite(func)
        return func
