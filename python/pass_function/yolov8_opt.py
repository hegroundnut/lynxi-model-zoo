from pass_function.common_pass import *

__all__ = [
    "Yolov8",
    "YoloSplit_yolov8_pose",
]

@function_pass(opt_level=1, required=["InferType"])
class Yolov8:
    def __init__(self):
        pass

    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class Yolov8_pass1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Yolov8_pass1, self).__init__()
                self.x = wildcard()
                self.const1 = is_constant()
                self.const2 = is_constant()
                self.const3 = is_constant()
                self.const4 = is_constant()
                self.const5 = is_constant()
                self.const6 = is_constant()
                self.conv_const0 = is_constant()
                self.add_const0 = is_constant()
                self.conv_const1 = is_constant()
                self.add_const1 = is_constant()

                self.strided_slice_1 = is_op('strided_slice')(self.x,self.const1,self.const2,self.const3)
                self.strided_slice_2 = is_op('strided_slice')(self.x,self.const4,self.const5,self.const6)
                self.layout_transform_1 = is_op('layout_transform')(self.strided_slice_1)
                self.layout_transform_3 = is_op('layout_transform')(self.strided_slice_2)

                self.conv0 = is_op('nn.conv2d')(self.strided_slice_1,self.conv_const0)
                self.add0 = is_op('add')(self.conv0, self.add_const0)
                self.sigmoid0 = is_op('sigmoid')(self.add0)
                self.mul0 = is_op('multiply')(self.sigmoid0, self.add0)

                self.conv1 = is_op('nn.conv2d')(self.mul0,self.conv_const1)
                self.add1 = is_op('add')(self.conv1, self.add_const1)
                self.sigmoid1 = is_op('sigmoid')(self.add1)
                self.mul1 = is_op('multiply')(self.sigmoid1, self.add1)

                self.layout_transform_2 = is_op('layout_transform')(self.mul1)

                self.add2 = is_op('add')(self.layout_transform_2, self.layout_transform_1)
                self.tuple = is_tuple([self.layout_transform_3, self.layout_transform_1,self.add2])
                self.concant = is_op('concatenate')(self.tuple)
                self.layout_transform_4 = is_op('layout_transform')(self.concant)
                self.pattern = self.layout_transform_4


            def callback(self, pre, post, node_map):
                mul1 = node_map[self.mul1][0]
                strided_slice_1 = node_map[self.strided_slice_1][0]
                strided_slice_2 = node_map[self.strided_slice_2][0]
                new_add = relay.op.add(mul1, strided_slice_1)
                new_concant = relay.concatenate([strided_slice_2, strided_slice_1,new_add], axis=-1)
                print("=====Yolov8_pass1_optimize=====")
                return new_concant

        class Yolov8_pass2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Yolov8_pass2, self).__init__()
                self.x = wildcard()
                self.const1 = is_constant()
                self.const2 = is_constant()
                self.const3 = is_constant()
                self.const4 = is_constant()
                self.const5 = is_constant()
                self.const6 = is_constant()
                self.conv_const0 = is_constant()
                self.add_const0 = is_constant()
                self.conv_const1 = is_constant()
                self.add_const1 = is_constant()
                self.conv_const2 = is_constant()
                self.add_const2 = is_constant()
                self.conv_const3 = is_constant()
                self.add_const3 = is_constant()

                self.strided_slice_1 = is_op('strided_slice')(self.x,self.const1,self.const2,self.const3)
                self.strided_slice_2 = is_op('strided_slice')(self.x,self.const4,self.const5,self.const6)

                self.layout_transform_1 = is_op('layout_transform')(self.strided_slice_2)
                self.layout_transform_2 = is_op('layout_transform')(self.strided_slice_1)

                self.conv0 = is_op('nn.conv2d')(self.strided_slice_1,self.conv_const0)
                self.add0 = is_op('add')(self.conv0, self.add_const0)
                self.sigmoid0 = is_op('sigmoid')(self.add0)
                self.mul0 = is_op('multiply')(self.sigmoid0, self.add0)

                self.conv1 = is_op('nn.conv2d')(self.mul0,self.conv_const1)
                self.add1 = is_op('add')(self.conv1, self.add_const1)
                self.sigmoid1 = is_op('sigmoid')(self.add1)
                self.mul1 = is_op('multiply')(self.sigmoid1, self.add1)

                self.layout_transform_3 = is_op('layout_transform')(self.mul1)
                self.add_0 = is_op('add')(self.mul1, self.strided_slice_1)

                self.conv2 = is_op('nn.conv2d')(self.add_0,self.conv_const2)
                self.add2 = is_op('add')(self.conv2, self.add_const2)
                self.sigmoid2 = is_op('sigmoid')(self.add2)
                self.mul2 = is_op('multiply')(self.sigmoid2, self.add2)

                self.conv3 = is_op('nn.conv2d')(self.mul2,self.conv_const3)
                self.add3 = is_op('add')(self.conv3, self.add_const3)
                self.sigmoid3 = is_op('sigmoid')(self.add3)
                self.mul3 = is_op('multiply')(self.sigmoid3, self.add3)
                self.layout_transform_4 = is_op('layout_transform')(self.mul3)

                self.add_1 = is_op('add')(self.layout_transform_2, self.layout_transform_3)
                self.add_2 = is_op('add')(self.add_1, self.layout_transform_4)

                self.tuple = is_tuple([self.layout_transform_1, self.layout_transform_2,self.add_1,self.add_2])
                self.concant = is_op('concatenate')(self.tuple)
                self.layout_transform_5 = is_op('layout_transform')(self.concant)
                self.pattern = self.layout_transform_5


            def callback(self, pre, post, node_map):
                mul1 = node_map[self.mul1][0]
                mul3 = node_map[self.mul3][0]
                strided_slice_1 = node_map[self.strided_slice_1][0]
                strided_slice_2 = node_map[self.strided_slice_2][0]
                new_add_1 = relay.op.add(mul1, strided_slice_1)
                new_add_2 = relay.op.add(mul3, new_add_1)
                new_concant = relay.concatenate([strided_slice_2, strided_slice_1,new_add_1,new_add_2], axis=-1)
                print("=====Yolov8_pass2_optimize=====")
                return new_concant

        class Yolov8_pass3(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Yolov8_pass3, self).__init__()
                self.x = wildcard()
                self.const1 = is_constant()
                self.const2 = is_constant()
                self.const3 = is_constant()
                self.const4 = is_constant()
                self.const5 = is_constant()
                self.const6 = is_constant()
                self.conv_const0 = is_constant()
                self.add_const0 = is_constant()
                self.conv_const1 = is_constant()
                self.add_const1 = is_constant()
                self.conv_const2 = is_constant()
                self.add_const2 = is_constant()
                self.conv_const3 = is_constant()
                self.add_const3 = is_constant()
                self.conv_const4 = is_constant()
                self.add_const4 = is_constant()
                self.conv_const5 = is_constant()
                self.add_const5 = is_constant()
                self.conv_const6 = is_constant()
                self.add_const6 = is_constant()
                self.conv_const7 = is_constant()
                self.add_const7 = is_constant()

                self.strided_slice_1 = is_op('strided_slice')(self.x,self.const1,self.const2,self.const3)
                self.strided_slice_2 = is_op('strided_slice')(self.x,self.const4,self.const5,self.const6)

                self.layout_transform_2 = is_op('layout_transform')(self.strided_slice_1)
                self.layout_transform_1 = is_op('layout_transform')(self.strided_slice_2)

                self.conv0 = is_op('nn.conv2d')(self.strided_slice_1,self.conv_const0)
                self.add0 = is_op('add')(self.conv0, self.add_const0)
                self.sigmoid0 = is_op('sigmoid')(self.add0)
                self.mul0 = is_op('multiply')(self.sigmoid0, self.add0)
                self.conv1 = is_op('nn.conv2d')(self.mul0,self.conv_const1)
                self.add1 = is_op('add')(self.conv1, self.add_const1)
                self.sigmoid1 = is_op('sigmoid')(self.add1)
                self.mul1 = is_op('multiply')(self.sigmoid1, self.add1)  #-------

                self.layout_transform_3 = is_op('layout_transform')(self.mul1)
                self.add_0 = is_op('add')(self.mul1, self.strided_slice_1)

                self.conv2 = is_op('nn.conv2d')(self.add_0,self.conv_const2)
                self.add2 = is_op('add')(self.conv2, self.add_const2)
                self.sigmoid2 = is_op('sigmoid')(self.add2)
                self.mul2 = is_op('multiply')(self.sigmoid2, self.add2)
                self.conv3 = is_op('nn.conv2d')(self.mul2,self.conv_const3)
                self.add3 = is_op('add')(self.conv3, self.add_const3)
                self.sigmoid3 = is_op('sigmoid')(self.add3)
                self.mul3 = is_op('multiply')(self.sigmoid3, self.add3)  #-------

                self.layout_transform_4 = is_op('layout_transform')(self.mul3)

                self.add_1 = is_op('add')(self.layout_transform_2, self.layout_transform_3)
                self.add_2 = is_op('add')(self.add_1, self.layout_transform_4)

                self.layout_transform_5 = is_op('layout_transform')(self.add_2)

                self.conv4 = is_op('nn.conv2d')(self.layout_transform_5,self.conv_const4)
                self.add4 = is_op('add')(self.conv4, self.add_const4)
                self.sigmoid4 = is_op('sigmoid')(self.add4)
                self.mul4 = is_op('multiply')(self.sigmoid4, self.add4)
                self.conv5 = is_op('nn.conv2d')(self.mul4,self.conv_const5)
                self.add5 = is_op('add')(self.conv5, self.add_const5)
                self.sigmoid5 = is_op('sigmoid')(self.add5)
                self.mul5 = is_op('multiply')(self.sigmoid5, self.add5)

                self.layout_transform_6 = is_op('layout_transform')(self.mul5)
                self.add_3 = is_op('add')(self.layout_transform_6, self.add_2)
                self.layout_transform_7 = is_op('layout_transform')(self.add_3)

                self.conv6 = is_op('nn.conv2d')(self.layout_transform_7,self.conv_const6)
                self.add6 = is_op('add')(self.conv6, self.add_const6)
                self.sigmoid6 = is_op('sigmoid')(self.add6)
                self.mul6 = is_op('multiply')(self.sigmoid6, self.add6)
                self.conv7 = is_op('nn.conv2d')(self.mul6,self.conv_const7)
                self.add7 = is_op('add')(self.conv7, self.add_const7)
                self.sigmoid7 = is_op('sigmoid')(self.add7)
                self.mul7 = is_op('multiply')(self.sigmoid7, self.add7)
                self.layout_transform_8 = is_op('layout_transform')(self.mul7)
                self.add_4 = is_op('add')(self.layout_transform_8, self.add_3)
                self.tuple = is_tuple([self.layout_transform_1, self.layout_transform_2,self.add_1,self.add_2,self.add_3,self.add_4])
                self.concant = is_op('concatenate')(self.tuple)
                self.layout_transform_o = is_op('layout_transform')(self.concant)
                self.pattern = self.layout_transform_o


            def callback(self, pre, post, node_map):
                mul1 = node_map[self.mul1][0]
                mul3 = node_map[self.mul3][0]
                strided_slice_1 = node_map[self.strided_slice_1][0]
                strided_slice_2 = node_map[self.strided_slice_2][0]
                new_add_1 = relay.op.add(mul1, strided_slice_1)
                new_add_2 = relay.op.add(mul3, new_add_1)

                conv4 = node_map[self.conv4][0]
                conv5 = node_map[self.conv5][0]
                new_conv4 = relay.nn.conv2d(new_add_2, node_map[self.conv_const4][0], strides=conv4.attrs["strides"], padding=conv4.attrs["padding"],
                                                        dilation=conv4.attrs["dilation"], kernel_size=conv4.attrs["kernel_size"],
                                                        data_layout=conv4.attrs["data_layout"], kernel_layout=conv4.attrs["kernel_layout"], is_depthwise=conv4.attrs["is_depthwise"],
                                                        groups=conv4.attrs["groups"], channels=conv4.attrs["channels"], out_dtype=conv4.attrs["out_dtype"])
                new_add4 = relay.add(new_conv4,node_map[self.add_const4][0])
                new_sigmoid4 = relay.sigmoid(new_add4)
                new_mul4 = relay.multiply(new_sigmoid4, new_add4)
                new_conv5 = relay.nn.conv2d(new_mul4, node_map[self.conv_const5][0], strides=conv5.attrs["strides"], padding=conv5.attrs["padding"],
                                                        dilation=conv5.attrs["dilation"], kernel_size=conv5.attrs["kernel_size"],
                                                        data_layout=conv5.attrs["data_layout"], kernel_layout=conv5.attrs["kernel_layout"], is_depthwise=conv5.attrs["is_depthwise"],
                                                        groups=conv5.attrs["groups"], channels=conv5.attrs["channels"], out_dtype=conv5.attrs["out_dtype"])
                new_add5 = relay.add(new_conv5,node_map[self.add_const5][0])
                new_sigmoid5 = relay.sigmoid(new_add5)
                new_mul5 = relay.multiply(new_sigmoid5, new_add5)

                new_add_3 = relay.op.add(new_mul5, new_add_2)

                conv6 = node_map[self.conv6][0]
                conv7 = node_map[self.conv7][0]
                new_conv6 = relay.nn.conv2d(new_add_3, node_map[self.conv_const6][0], strides=conv6.attrs["strides"], padding=conv6.attrs["padding"],
                                                        dilation=conv6.attrs["dilation"], kernel_size=conv6.attrs["kernel_size"],
                                                        data_layout=conv6.attrs["data_layout"], kernel_layout=conv6.attrs["kernel_layout"], is_depthwise=conv6.attrs["is_depthwise"],
                                                        groups=conv6.attrs["groups"], channels=conv6.attrs["channels"], out_dtype=conv6.attrs["out_dtype"])
                new_add6 = relay.add(new_conv6,node_map[self.add_const6][0])
                new_sigmoid6 = relay.sigmoid(new_add6)
                new_mul6 = relay.multiply(new_sigmoid6, new_add6)
                new_conv7 = relay.nn.conv2d(new_mul6, node_map[self.conv_const7][0], strides=conv7.attrs["strides"], padding=conv7.attrs["padding"],
                                                        dilation=conv7.attrs["dilation"], kernel_size=conv7.attrs["kernel_size"],
                                                        data_layout=conv7.attrs["data_layout"], kernel_layout=conv7.attrs["kernel_layout"], is_depthwise=conv7.attrs["is_depthwise"],
                                                        groups=conv7.attrs["groups"], channels=conv7.attrs["channels"], out_dtype=conv7.attrs["out_dtype"])
                new_add7 = relay.add(new_conv7,node_map[self.add_const7][0])
                new_sigmoid7 = relay.sigmoid(new_add7)
                new_mul7 = relay.multiply(new_sigmoid7, new_add7)

                new_add_4 = relay.op.add(new_mul7, new_add_3)
                new_concant = relay.concatenate([strided_slice_2, strided_slice_1,new_add_1,new_add_2,new_add_3,new_add_4], axis=-1)
                print("=====Yolov8_pass3_optimize=====")
                return new_concant

        class Yolov8_pass4(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Yolov8_pass4, self).__init__()
                self.x = wildcard()
                self.const1 = is_constant()
                self.const2 = is_constant()
                self.const3 = is_constant()
                self.const4 = is_constant()
                self.const5 = is_constant()
                self.const6 = is_constant()
                self.conv_const0 = is_constant()
                self.add_const0 = is_constant()
                self.conv_const1 = is_constant()
                self.add_const1 = is_constant()
                self.conv_const2 = is_constant()
                self.add_const2 = is_constant()
                self.conv_const3 = is_constant()
                self.add_const3 = is_constant()
                self.conv_const4 = is_constant()
                self.add_const4 = is_constant()
                self.conv_const5 = is_constant()
                self.add_const5 = is_constant()
                self.conv_const6 = is_constant()
                self.add_const6 = is_constant()
                self.conv_const7 = is_constant()
                self.add_const7 = is_constant()

                self.strided_slice_1 = is_op('strided_slice')(self.x,self.const1,self.const2,self.const3)
                self.strided_slice_2 = is_op('strided_slice')(self.x,self.const4,self.const5,self.const6)

                self.layout_transform_2 = is_op('layout_transform')(self.strided_slice_1)
                self.layout_transform_1 = is_op('layout_transform')(self.strided_slice_2)

                self.conv0 = is_op('nn.conv2d')(self.strided_slice_1,self.conv_const0)
                self.add0 = is_op('add')(self.conv0, self.add_const0)
                self.sigmoid0 = is_op('sigmoid')(self.add0)
                self.mul0 = is_op('multiply')(self.sigmoid0, self.add0)
                self.conv1 = is_op('nn.conv2d')(self.mul0,self.conv_const1)
                self.add1 = is_op('add')(self.conv1, self.add_const1)
                self.sigmoid1 = is_op('sigmoid')(self.add1)
                self.mul1 = is_op('multiply')(self.sigmoid1, self.add1)  #-------

                self.layout_transform_3 = is_op('layout_transform')(self.mul1)
                self.add_0 = is_op('add')(self.mul1, self.strided_slice_1)

                self.conv2 = is_op('nn.conv2d')(self.add_0,self.conv_const2)
                self.add2 = is_op('add')(self.conv2, self.add_const2)
                self.sigmoid2 = is_op('sigmoid')(self.add2)
                self.mul2 = is_op('multiply')(self.sigmoid2, self.add2)
                self.conv3 = is_op('nn.conv2d')(self.mul2,self.conv_const3)
                self.add3 = is_op('add')(self.conv3, self.add_const3)
                self.sigmoid3 = is_op('sigmoid')(self.add3)
                self.mul3 = is_op('multiply')(self.sigmoid3, self.add3)  #-------

                self.layout_transform_4 = is_op('layout_transform')(self.mul3)

                self.add_1 = is_op('add')(self.layout_transform_2, self.layout_transform_3)
                self.add_2 = is_op('add')(self.add_1, self.layout_transform_4)

                self.layout_transform_5 = is_op('layout_transform')(self.add_2)

                self.conv4 = is_op('nn.conv2d')(self.layout_transform_5,self.conv_const4)
                self.add4 = is_op('add')(self.conv4, self.add_const4)
                self.sigmoid4 = is_op('sigmoid')(self.add4)
                self.mul4 = is_op('multiply')(self.sigmoid4, self.add4)
                self.conv5 = is_op('nn.conv2d')(self.mul4,self.conv_const5)
                self.add5 = is_op('add')(self.conv5, self.add_const5)
                self.sigmoid5 = is_op('sigmoid')(self.add5)
                self.mul5 = is_op('multiply')(self.sigmoid5, self.add5)

                self.layout_transform_6 = is_op('layout_transform')(self.mul5)
                self.add_3 = is_op('add')(self.layout_transform_6, self.add_2)
                self.tuple = is_tuple([self.layout_transform_1, self.layout_transform_2,self.add_1,self.add_2,self.add_3])

                self.concant = is_op('concatenate')(self.tuple)
                self.layout_transform_o = is_op('layout_transform')(self.concant)
                self.pattern = self.layout_transform_o


            def callback(self, pre, post, node_map):
                mul1 = node_map[self.mul1][0]
                mul3 = node_map[self.mul3][0]
                strided_slice_1 = node_map[self.strided_slice_1][0]
                strided_slice_2 = node_map[self.strided_slice_2][0]
                new_add_1 = relay.op.add(mul1, strided_slice_1)
                new_add_2 = relay.op.add(mul3, new_add_1)

                conv4 = node_map[self.conv4][0]
                conv5 = node_map[self.conv5][0]
                new_conv4 = relay.nn.conv2d(new_add_2, node_map[self.conv_const4][0], strides=conv4.attrs["strides"], padding=conv4.attrs["padding"],
                                                        dilation=conv4.attrs["dilation"], kernel_size=conv4.attrs["kernel_size"],
                                                        data_layout=conv4.attrs["data_layout"], kernel_layout=conv4.attrs["kernel_layout"], is_depthwise=conv4.attrs["is_depthwise"],
                                                        groups=conv4.attrs["groups"], channels=conv4.attrs["channels"], out_dtype=conv4.attrs["out_dtype"])
                new_add4 = relay.add(new_conv4,node_map[self.add_const4][0])
                new_sigmoid4 = relay.sigmoid(new_add4)
                new_mul4 = relay.multiply(new_sigmoid4, new_add4)
                new_conv5 = relay.nn.conv2d(new_mul4, node_map[self.conv_const5][0], strides=conv5.attrs["strides"], padding=conv5.attrs["padding"],
                                                        dilation=conv5.attrs["dilation"], kernel_size=conv5.attrs["kernel_size"],
                                                        data_layout=conv5.attrs["data_layout"], kernel_layout=conv5.attrs["kernel_layout"], is_depthwise=conv5.attrs["is_depthwise"],
                                                        groups=conv5.attrs["groups"], channels=conv5.attrs["channels"], out_dtype=conv5.attrs["out_dtype"])
                new_add5 = relay.add(new_conv5,node_map[self.add_const5][0])
                new_sigmoid5 = relay.sigmoid(new_add5)
                new_mul5 = relay.multiply(new_sigmoid5, new_add5)

                new_add_3 = relay.op.add(new_mul5, new_add_2)
                new_concant = relay.concatenate([strided_slice_2, strided_slice_1,new_add_1,new_add_2,new_add_3], axis=-1)

                print("=====Yolov8_pass4_optimize=====")
                return new_concant

        class Yolov8_pass5(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(Yolov8_pass5, self).__init__()
                self.x = wildcard()
                self.const1 = is_constant()
                self.const2 = is_constant()
                self.const3 = is_constant()
                self.const4 = is_constant()
                self.const5 = is_constant()
                self.const6 = is_constant()
                self.conv_const0 = is_constant()
                self.add_const0 = is_constant()
                self.conv_const1 = is_constant()
                self.add_const1 = is_constant()
                self.conv_const2 = is_constant()
                self.add_const2 = is_constant()
                self.conv_const3 = is_constant()
                self.add_const3 = is_constant()
                self.conv_const4 = is_constant()
                self.add_const4 = is_constant()
                self.conv_const5 = is_constant()
                self.add_const5 = is_constant()
                self.conv_const6 = is_constant()
                self.add_const6 = is_constant()
                self.conv_const7 = is_constant()
                self.add_const7 = is_constant()
                self.conv_const8 = is_constant()
                self.add_const8 = is_constant()
                self.conv_const9 = is_constant()
                self.add_const9 = is_constant()
                self.conv_const10 = is_constant()
                self.add_const10 = is_constant()
                self.conv_const11 = is_constant()
                self.add_const11 = is_constant()

                self.strided_slice_1 = is_op('strided_slice')(self.x,self.const1,self.const2,self.const3)
                self.strided_slice_2 = is_op('strided_slice')(self.x,self.const4,self.const5,self.const6)

                self.layout_transform_2 = is_op('layout_transform')(self.strided_slice_1)
                self.layout_transform_1 = is_op('layout_transform')(self.strided_slice_2)

                self.conv0 = is_op('nn.conv2d')(self.strided_slice_1,self.conv_const0)
                self.add0 = is_op('add')(self.conv0, self.add_const0)
                self.sigmoid0 = is_op('sigmoid')(self.add0)
                self.mul0 = is_op('multiply')(self.sigmoid0, self.add0)
                self.conv1 = is_op('nn.conv2d')(self.mul0,self.conv_const1)
                self.add1 = is_op('add')(self.conv1, self.add_const1)
                self.sigmoid1 = is_op('sigmoid')(self.add1)
                self.mul1 = is_op('multiply')(self.sigmoid1, self.add1)

                self.layout_transform_3 = is_op('layout_transform')(self.mul1)
                self.add_0 = is_op('add')(self.mul1, self.strided_slice_1)

                self.conv2 = is_op('nn.conv2d')(self.add_0,self.conv_const2)
                self.add2 = is_op('add')(self.conv2, self.add_const2)
                self.sigmoid2 = is_op('sigmoid')(self.add2)
                self.mul2 = is_op('multiply')(self.sigmoid2, self.add2)
                self.conv3 = is_op('nn.conv2d')(self.mul2,self.conv_const3)
                self.add3 = is_op('add')(self.conv3, self.add_const3)
                self.sigmoid3 = is_op('sigmoid')(self.add3)
                self.mul3 = is_op('multiply')(self.sigmoid3, self.add3)

                self.layout_transform_4 = is_op('layout_transform')(self.mul3)

                self.add_1 = is_op('add')(self.layout_transform_2, self.layout_transform_3)
                self.add_2 = is_op('add')(self.add_1, self.layout_transform_4)

                self.layout_transform_5 = is_op('layout_transform')(self.add_2)

                self.conv4 = is_op('nn.conv2d')(self.layout_transform_5,self.conv_const4)
                self.add4 = is_op('add')(self.conv4, self.add_const4)
                self.sigmoid4 = is_op('sigmoid')(self.add4)
                self.mul4 = is_op('multiply')(self.sigmoid4, self.add4)
                self.conv5 = is_op('nn.conv2d')(self.mul4,self.conv_const5)
                self.add5 = is_op('add')(self.conv5, self.add_const5)
                self.sigmoid5 = is_op('sigmoid')(self.add5)
                self.mul5 = is_op('multiply')(self.sigmoid5, self.add5)

                self.layout_transform_6 = is_op('layout_transform')(self.mul5)
                self.add_3 = is_op('add')(self.layout_transform_6, self.add_2)
                self.layout_transform_7 = is_op('layout_transform')(self.add_3)

                self.conv6 = is_op('nn.conv2d')(self.layout_transform_7,self.conv_const6)
                self.add6 = is_op('add')(self.conv6, self.add_const6)
                self.sigmoid6 = is_op('sigmoid')(self.add6)
                self.mul6 = is_op('multiply')(self.sigmoid6, self.add6)
                self.conv7 = is_op('nn.conv2d')(self.mul6,self.conv_const7)
                self.add7 = is_op('add')(self.conv7, self.add_const7)
                self.sigmoid7 = is_op('sigmoid')(self.add7)
                self.mul7 = is_op('multiply')(self.sigmoid7, self.add7)

                self.layout_transform_8 = is_op('layout_transform')(self.mul7)
                self.add_4 = is_op('add')(self.layout_transform_8, self.add_3)
                self.layout_transform_9 = is_op('layout_transform')(self.add_4)

                self.conv8 = is_op('nn.conv2d')(self.layout_transform_9,self.conv_const8)
                self.add8 = is_op('add')(self.conv8, self.add_const8)
                self.sigmoid8 = is_op('sigmoid')(self.add8)
                self.mul8 = is_op('multiply')(self.sigmoid8, self.add8)
                self.conv9 = is_op('nn.conv2d')(self.mul8,self.conv_const9)
                self.add9 = is_op('add')(self.conv9, self.add_const9)
                self.sigmoid9 = is_op('sigmoid')(self.add9)
                self.mul9 = is_op('multiply')(self.sigmoid9, self.add9)

                self.layout_transform_10 = is_op('layout_transform')(self.mul9)
                self.add_5 = is_op('add')(self.layout_transform_10, self.add_4)
                self.layout_transform_11 = is_op('layout_transform')(self.add_5)

                self.conv10 = is_op('nn.conv2d')(self.layout_transform_11,self.conv_const10)
                self.add10 = is_op('add')(self.conv10, self.add_const10)
                self.sigmoid10 = is_op('sigmoid')(self.add10)
                self.mul10 = is_op('multiply')(self.sigmoid10, self.add10)
                self.conv11 = is_op('nn.conv2d')(self.mul10,self.conv_const11)
                self.add11 = is_op('add')(self.conv11, self.add_const11)
                self.sigmoid11 = is_op('sigmoid')(self.add11)
                self.mul11 = is_op('multiply')(self.sigmoid11, self.add11)
                self.layout_transform_12 = is_op('layout_transform')(self.mul11)
                self.add_6 = is_op('add')(self.layout_transform_12, self.add_5)
                self.tuple = is_tuple([self.layout_transform_1, self.layout_transform_2,self.add_1,self.add_2,self.add_3,self.add_4,self.add_5,self.add_6])
                self.concant = is_op('concatenate')(self.tuple)
                self.layout_transform_o = is_op('layout_transform')(self.concant)
                self.pattern = self.layout_transform_o

            def callback(self, pre, post, node_map):
                mul1 = node_map[self.mul1][0]
                mul3 = node_map[self.mul3][0]
                strided_slice_1 = node_map[self.strided_slice_1][0]
                strided_slice_2 = node_map[self.strided_slice_2][0]
                new_add_1 = relay.op.add(mul1, strided_slice_1)
                new_add_2 = relay.op.add(mul3, new_add_1)
                conv4 = node_map[self.conv4][0]
                conv5 = node_map[self.conv5][0]
                new_conv4 = relay.nn.conv2d(new_add_2, node_map[self.conv_const4][0], strides=conv4.attrs["strides"], padding=conv4.attrs["padding"],
                                                        dilation=conv4.attrs["dilation"], kernel_size=conv4.attrs["kernel_size"],
                                                        data_layout=conv4.attrs["data_layout"], kernel_layout=conv4.attrs["kernel_layout"], is_depthwise=conv4.attrs["is_depthwise"],
                                                        groups=conv4.attrs["groups"], channels=conv4.attrs["channels"], out_dtype=conv4.attrs["out_dtype"])
                new_add4 = relay.add(new_conv4,node_map[self.add_const4][0])
                new_sigmoid4 = relay.sigmoid(new_add4)
                new_mul4 = relay.multiply(new_sigmoid4, new_add4)
                new_conv5 = relay.nn.conv2d(new_mul4, node_map[self.conv_const5][0], strides=conv5.attrs["strides"], padding=conv5.attrs["padding"],
                                                        dilation=conv5.attrs["dilation"], kernel_size=conv5.attrs["kernel_size"],
                                                        data_layout=conv5.attrs["data_layout"], kernel_layout=conv5.attrs["kernel_layout"], is_depthwise=conv5.attrs["is_depthwise"],
                                                        groups=conv5.attrs["groups"], channels=conv5.attrs["channels"], out_dtype=conv5.attrs["out_dtype"])
                new_add5 = relay.add(new_conv5,node_map[self.add_const5][0])
                new_sigmoid5 = relay.sigmoid(new_add5)
                new_mul5 = relay.multiply(new_sigmoid5, new_add5)
                new_add_3 = relay.op.add(new_mul5, new_add_2)
                conv6 = node_map[self.conv6][0]
                conv7 = node_map[self.conv7][0]
                new_conv6 = relay.nn.conv2d(new_add_3, node_map[self.conv_const6][0], strides=conv6.attrs["strides"], padding=conv6.attrs["padding"],
                                                        dilation=conv6.attrs["dilation"], kernel_size=conv6.attrs["kernel_size"],
                                                        data_layout=conv6.attrs["data_layout"], kernel_layout=conv6.attrs["kernel_layout"], is_depthwise=conv6.attrs["is_depthwise"],
                                                        groups=conv6.attrs["groups"], channels=conv6.attrs["channels"], out_dtype=conv6.attrs["out_dtype"])
                new_add6 = relay.add(new_conv6,node_map[self.add_const6][0])
                new_sigmoid6 = relay.sigmoid(new_add6)
                new_mul6 = relay.multiply(new_sigmoid6, new_add6)
                new_conv7 = relay.nn.conv2d(new_mul6, node_map[self.conv_const7][0], strides=conv7.attrs["strides"], padding=conv7.attrs["padding"],
                                                        dilation=conv7.attrs["dilation"], kernel_size=conv7.attrs["kernel_size"],
                                                        data_layout=conv7.attrs["data_layout"], kernel_layout=conv7.attrs["kernel_layout"], is_depthwise=conv7.attrs["is_depthwise"],
                                                        groups=conv7.attrs["groups"], channels=conv7.attrs["channels"], out_dtype=conv7.attrs["out_dtype"])
                new_add7 = relay.add(new_conv7,node_map[self.add_const7][0])
                new_sigmoid7 = relay.sigmoid(new_add7)
                new_mul7 = relay.multiply(new_sigmoid7, new_add7)

                new_add_4 = relay.op.add(new_mul7, new_add_3)

                conv8 = node_map[self.conv8][0]
                conv9 = node_map[self.conv9][0]
                new_conv8 = relay.nn.conv2d(new_add_4, node_map[self.conv_const8][0], strides=conv8.attrs["strides"], padding=conv8.attrs["padding"],
                                                        dilation=conv8.attrs["dilation"], kernel_size=conv8.attrs["kernel_size"],
                                                        data_layout=conv8.attrs["data_layout"], kernel_layout=conv8.attrs["kernel_layout"], is_depthwise=conv8.attrs["is_depthwise"],
                                                        groups=conv8.attrs["groups"], channels=conv8.attrs["channels"], out_dtype=conv8.attrs["out_dtype"])
                new_add8 = relay.add(new_conv8,node_map[self.add_const8][0])
                new_sigmoid8 = relay.sigmoid(new_add8)
                new_mul8 = relay.multiply(new_sigmoid8, new_add8)
                new_conv9 = relay.nn.conv2d(new_mul8, node_map[self.conv_const9][0], strides=conv9.attrs["strides"], padding=conv9.attrs["padding"],
                                                        dilation=conv9.attrs["dilation"], kernel_size=conv9.attrs["kernel_size"],
                                                        data_layout=conv9.attrs["data_layout"], kernel_layout=conv9.attrs["kernel_layout"], is_depthwise=conv9.attrs["is_depthwise"],
                                                        groups=conv9.attrs["groups"], channels=conv9.attrs["channels"], out_dtype=conv9.attrs["out_dtype"])
                new_add9 = relay.add(new_conv9,node_map[self.add_const9][0])
                new_sigmoid9 = relay.sigmoid(new_add9)
                new_mul9 = relay.multiply(new_sigmoid9, new_add9)

                new_add_5 = relay.op.add(new_mul9, new_add_4)

                conv10 = node_map[self.conv10][0]
                conv11 = node_map[self.conv11][0]
                new_conv10 = relay.nn.conv2d(new_add_5, node_map[self.conv_const10][0], strides=conv10.attrs["strides"], padding=conv10.attrs["padding"],
                                                        dilation=conv10.attrs["dilation"], kernel_size=conv10.attrs["kernel_size"],
                                                        data_layout=conv10.attrs["data_layout"], kernel_layout=conv10.attrs["kernel_layout"], is_depthwise=conv10.attrs["is_depthwise"],
                                                        groups=conv10.attrs["groups"], channels=conv10.attrs["channels"], out_dtype=conv10.attrs["out_dtype"])
                new_add10 = relay.add(new_conv10,node_map[self.add_const10][0])
                new_sigmoid10 = relay.sigmoid(new_add10)
                new_mul10 = relay.multiply(new_sigmoid10, new_add10)
                new_conv11 = relay.nn.conv2d(new_mul10, node_map[self.conv_const11][0], strides=conv11.attrs["strides"], padding=conv11.attrs["padding"],
                                                        dilation=conv11.attrs["dilation"], kernel_size=conv11.attrs["kernel_size"],
                                                        data_layout=conv11.attrs["data_layout"], kernel_layout=conv11.attrs["kernel_layout"], is_depthwise=conv11.attrs["is_depthwise"],
                                                        groups=conv11.attrs["groups"], channels=conv11.attrs["channels"], out_dtype=conv11.attrs["out_dtype"])
                new_add11 = relay.add(new_conv11,node_map[self.add_const11][0])
                new_sigmoid11 = relay.sigmoid(new_add11)
                new_mul11 = relay.multiply(new_sigmoid11, new_add11)

                new_add_6 = relay.op.add(new_mul11, new_add_5)
                new_concant = relay.concatenate([strided_slice_2, strided_slice_1,new_add_1,new_add_2,new_add_3,new_add_4,new_add_5,new_add_6], axis=-1)
                print("=====Yolov8_pass5_optimize=====")
                return new_concant


        rewriter1 = Yolov8_pass1()
        rewriter2 = Yolov8_pass2()
        rewriter3 = Yolov8_pass3()
        rewriter4 = Yolov8_pass4()
        rewriter5 = Yolov8_pass5()
        func = rewriter1.rewrite(func)
        func = rewriter2.rewrite(func)
        func = rewriter3.rewrite(func)
        func = rewriter4.rewrite(func)
        func = rewriter5.rewrite(func)

        return func

@function_pass(opt_level=1, required=["InferType"])
class YoloSplit_yolov8_pose:
    """
    split group Conv2DTranspose

    Parameters
    ----------

    Returns
    -------
    pass: FunctionPass
      The pass.
    """


    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):

        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class YoloSplitInput(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(YoloSplitInput, self).__init__()
                self.inp = wildcard()
                self.w1 = is_constant()
                self.add1 = is_constant()
                self.conv1 = is_op('nn.conv2d')(self.inp, self.w1)
                self.pattern = is_op('add')(self.conv1, self.add1)
                self.relu = is_op('nn.leaky_relu')(self.pattern)
                self.w2 = is_constant()
                self.add2 = is_constant()
                self.conv2 = is_op('nn.conv2d')(self.relu, self.w2)
                self.pattern = is_op('add')(self.conv2, self.add2)

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                w1 = node_map[self.w1][0]
                add1 = node_map[self.add1][0]
                conv1 = node_map[self.conv1][0]
                relu = node_map[self.relu][0]
                w2 = node_map[self.w2][0]
                add2 = node_map[self.add2][0]
                conv2 = node_map[self.conv2][0]
                try:
                    input_shape = [i.value for i in input_0.checked_type.shape]
                    w1_shape = [i.value for i in w1.checked_type.shape]
                    add1_shape = [i.value for i in add1.checked_type.shape]
                    w2_shape = [i.value for i in w2.checked_type.shape]
                    add2_shape = [i.value for i in add2.checked_type.shape]
                except:
                    return post
                if input_shape == [1,416,416,3] and w1_shape == [32, 3, 3, 3] and add1_shape == [32] and w2_shape == [64, 3, 3, 32] and add2_shape == [64]:
                    w1_1, w1_2 = relay.split(w1, 2, 0)
                    w2_1, w2_2 = relay.split(w2, 2, 3)
                    add1_const1, add1_const2 = relay.split(add1, 2, 0)
                    relu_params = relu.attrs["alpha"]
                    conv1_1 = relay.nn.conv2d(input_0, w1_1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    conv1_2 = relay.nn.conv2d(input_0, w1_2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    add1_1 = relay.add(conv1_1, add1_const1)
                    add1_2 = relay.add(conv1_2, add1_const2)
                    relu_1 = relay.nn.leaky_relu(add1_1, relu_params)
                    relu_2 = relay.nn.leaky_relu(add1_2, relu_params)
                    conv2_1 = relay.nn.conv2d(relu_1, w2_1, strides=conv2.attrs["strides"], padding=conv2.attrs["padding"], dilation=conv2.attrs["dilation"],
                                groups=conv2.attrs["groups"], channels=conv2.attrs["channels"], kernel_size=conv2.attrs["kernel_size"],
                                data_layout=conv2.attrs["data_layout"],kernel_layout=conv2.attrs["kernel_layout"],is_depthwise=conv2.attrs["is_depthwise"])
                    conv2_2 = relay.nn.conv2d(relu_2, w2_2, strides=conv2.attrs["strides"], padding=conv2.attrs["padding"], dilation=conv2.attrs["dilation"],
                                groups=conv2.attrs["groups"], channels=conv2.attrs["channels"], kernel_size=conv2.attrs["kernel_size"],
                                data_layout=conv2.attrs["data_layout"],kernel_layout=conv2.attrs["kernel_layout"],is_depthwise=conv2.attrs["is_depthwise"])
                    add2_1 = relay.add(conv2_1, add2)
                    out = relay.add(add2_1, conv2_2)
                    return out
                else:
                    return post

        class YoloSplitConcat1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(YoloSplitConcat1, self).__init__()
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.inputs = is_tuple([self.input1, self.input2])
                self.concat = is_op("concatenate")(self.inputs)
                self.w1 = is_constant()
                self.add1 = is_constant()
                self.conv1 = is_op('nn.conv2d')(self.concat, self.w1)
                self.pattern = is_op('add')(self.conv1, self.add1)

            def callback(self, pre, post, node_map):
                import lyngor
                input1 = node_map[self.input1][0]
                input2 = node_map[self.input2][0]
                concat = node_map[self.concat][0]
                w1 = node_map[self.w1][0]
                add1 = node_map[self.add1][0]
                conv1 = node_map[self.conv1][0]
                w1 = relay.transpose(w1, [3, 0, 1, 2])
                try:
                    input1_shape = [i.value for i in input1.checked_type.shape]
                    input2_shape = [i.value for i in input2.checked_type.shape]
                    concat_shape = [i.value for i in concat.checked_type.shape]
                    conv_shape = [i.value for i in conv1.checked_type.shape]
                    w1_shape = [i.value for i in w1.checked_type.shape]
                    add1_shape = [i.value for i in add1.checked_type.shape]
                except:
                    input1_shape = [i for i in lyngor.infer_shape(input1)]
                    input2_shape = [i for i in lyngor.infer_shape(input2)]
                    concat_shape = [i for i in lyngor.infer_shape(concat)]
                    conv_shape = [i for i in lyngor.infer_shape(conv1)]
                    w1_shape = [i for i in lyngor.infer_shape(w1)]
                    add1_shape = [i for i in lyngor.infer_shape(add1)]
                add1 = relay.reshape(add1, add1_shape[-1])
                if np.prod(concat_shape) > np.prod(conv_shape) and concat_shape[-1]>input1_shape[-1]:    #增加限制条件，必须是c维度的concat才能拆分卷积inc
                    w1_1, w1_2 = relay.split(w1, [input1_shape[-1]], 3)
                    conv1_1 = relay.nn.conv2d(input1, w1_1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout="OHWI",is_depthwise=conv1.attrs["is_depthwise"])
                    conv1_2 = relay.nn.conv2d(input2, w1_2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout="OHWI",is_depthwise=conv1.attrs["is_depthwise"])
                    add1_1 = relay.add(conv1_1, add1)
                    out = relay.add(add1_1, conv1_2)
                    return out
                elif input1_shape == [1,52,52,128] and input2_shape == [1,52,52,256] and concat_shape == [1,52,52,384] and conv_shape == [1, 52, 52, 128] and add1_shape == [128]:
                    w1_1, w1_2 = relay.split(w1, [input1_shape[-1]], 3)
                    conv1_1 = relay.nn.conv2d(input1, w1_1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    conv1_2 = relay.nn.conv2d(input2, w1_2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    add1_1 = relay.add(conv1_1, add1)
                    out = relay.add(add1_1, conv1_2)
                    return out
                else:
                    return post

        class YoloSplitConcat2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(YoloSplitConcat2, self).__init__()
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.inputs = is_tuple([self.input1, self.input2])
                self.concat = is_op("concatenate")(self.inputs)
                self.w1 = is_constant()
                self.add1 = is_constant()
                self.conv1 = is_op('nn.conv2d')(self.concat, self.w1)
                self.pattern = is_op('add')(self.conv1, self.add1)

            def callback(self, pre, post, node_map):
                input1 = node_map[self.input1][0]
                input2 = node_map[self.input2][0]
                concat = node_map[self.concat][0]
                w1 = node_map[self.w1][0]
                add1 = node_map[self.add1][0]
                conv1 = node_map[self.conv1][0]
                try:
                    input1_shape = [i.value for i in input1.checked_type.shape]
                    input2_shape = [i.value for i in input2.checked_type.shape]
                    concat_shape = [i.value for i in concat.checked_type.shape]
                    conv_shape = [i.value for i in conv1.checked_type.shape]
                    w1_shape = [i.value for i in w1.checked_type.shape]
                    add1_shape = [i.value for i in add1.checked_type.shape]
                except:
                    return post
                if input1_shape == [1,26,26,256] and input2_shape == [1,26,26,512] and concat_shape == [1,26,26,384*2] and conv_shape == [1, 26, 26, 256] and add1_shape == [256]:
                    w1_1, w1_2 = relay.split(w1, [256], 3)
                    conv1_1 = relay.nn.conv2d(input1, w1_1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    conv1_2 = relay.nn.conv2d(input2, w1_2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    add1_1 = relay.add(conv1_1, add1)
                    out = relay.add(add1_1, conv1_2)
                    return out
                else:
                    return post

        func = YoloSplitInput().rewrite(func)
        func = relay.frontend.common.infer_type(func)
        func = YoloSplitConcat1().rewrite(func)
        func = relay.frontend.common.infer_type(func)
        func = YoloSplitConcat2().rewrite(func)
        return func

