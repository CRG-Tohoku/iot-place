import omni
import omni.graph.core as og

class MyGauge:
    mesh_path = ""
    min_degree = 4
    max_degree = 268
    min_value = 0
    max_value = 1
    graph_path = f"/World/ROS_Gauges/Gauge_"
    manual = False
    # Unit of the values is MPa
    # "/Root/Gauge/Center/mesh_Pointer"

    def __init__(self, id, p_mesh_path, p_min_value = 0, p_max_value = 1, p_min_degree = 4, p_max_degree = 268, p_manual=False):
        self.mesh_path = p_mesh_path
        self.min_value = p_min_value
        self.max_value = p_max_value
        self.min_degree = p_min_degree
        self.max_degree = p_max_degree
        self.mesh_path = p_mesh_path
        self.manual = p_manual

        if p_manual:
            self.graph_path = f"/World/ROS_Gauges/Gauge_{id}"
            (my_omnigraph, nodes, _, dictionary) = og.Controller.edit(
                {"graph_path": self.graph_path, 
                "evaluator_name": "execution",
                "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_SIMULATION,},
                {
                    og.Controller.Keys.CREATE_NODES: [
                        ("ReadPrimAttribute", "omni.graph.nodes.ReadPrimAttribute"),
                        ("WritePrimAttribute", "omni.graph.nodes.WritePrimAttribute"),
                        ("BreakVector3", "omni.graph.nodes.BreakVector3"),
                        ("MakeVector3", "omni.graph.nodes.MakeVector3"),
                        ("ConstantFloat", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat1", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat2", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat3", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat4", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat5", "omni.graph.nodes.ConstantFloat"),
                        ("MyInput", "omni.graph.nodes.ConstantFloat"),
                        ("OnImpulseEvent","omni.graph.action.OnImpulseEvent"),
                        ("Minimum","omni.graph.nodes.Minimum"),
                        ("Maximum","omni.graph.nodes.Maximum"),
                        ("Multiply","omni.graph.nodes.Multiply"),
                        ("Divide","omni.graph.nodes.Divide"),
                        ("Add","omni.graph.nodes.Add"),
                        ("Subtract","omni.graph.nodes.Subtract"),
                    ],
                    og.Controller.Keys.CONNECT: [ 
                        ("BreakVector3.outputs:x", "MakeVector3.inputs:x"),
                        ("BreakVector3.outputs:y", "MakeVector3.inputs:y"),
                        ("ReadPrimAttribute.outputs:value", "BreakVector3.inputs:tuple"),
                        ("MakeVector3.outputs:tuple", "WritePrimAttribute.inputs:value"),
                        ("OnImpulseEvent.outputs:execOut", "WritePrimAttribute.inputs:execIn"),
                        ("ConstantFloat.inputs:value", "Minimum.inputs:b"),
                        ("ConstantFloat1.inputs:value", "Maximum.inputs:b"),
                        ("ConstantFloat2.inputs:value", "Multiply.inputs:b"),
                        ("ConstantFloat3.inputs:value", "Divide.inputs:b"),
                        ("ConstantFloat4.inputs:value", "Add.inputs:b"),
                        ("ConstantFloat5.inputs:value", "Subtract.inputs:b"),
                        ("MyInput.inputs:value", "Minimum.inputs:a"),
                        ("Minimum.outputs:minimum", "Maximum.inputs:a"),
                        ("Maximum.outputs:maximum", "Subtract.inputs:a"),
                        ("Subtract.outputs:difference", "Divide.inputs:a"),
                        ("Divide.outputs:result", "Multiply.inputs:a"),
                        ("Multiply.outputs:product", "Add.inputs:a"),
                        ("Add.outputs:sum", "MakeVector3.inputs:z"),
                    ],
                    og.Controller.Keys.SET_VALUES: [
                        ("ConstantFloat.inputs:value", p_max_value),
                        ("ConstantFloat1.inputs:value", p_min_value),
                        ("ConstantFloat2.inputs:value", p_max_degree - p_min_degree),
                        ("ConstantFloat3.inputs:value", p_max_value - p_min_value),
                        ("ConstantFloat4.inputs:value", p_min_degree),
                        ("ConstantFloat5.inputs:value", p_min_value),
                        ("MyInput.inputs:value", 0.3),
                        ("ReadPrimAttribute.inputs:prim", p_mesh_path),
                        ("ReadPrimAttribute.inputs:name", "xformOp:rotateXYZ"),
                        ("WritePrimAttribute.inputs:prim", p_mesh_path),
                        ("WritePrimAttribute.inputs:name", "xformOp:rotateXYZ"),
                    ],
                },
            )
        else:
            self.graph_path = f"/World/ROS_Gauges/Gauge_{id}"
            (my_omnigraph, nodes, _, dictionary) = og.Controller.edit(
                {"graph_path": self.graph_path, 
                "evaluator_name": "execution",
                "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_SIMULATION,},
                {
                    og.Controller.Keys.CREATE_NODES: [
                        ("ReadPrimAttribute", "omni.graph.nodes.ReadPrimAttribute"),
                        ("WritePrimAttribute", "omni.graph.nodes.WritePrimAttribute"),
                        ("BreakVector3", "omni.graph.nodes.BreakVector3"),
                        ("MakeVector3", "omni.graph.nodes.MakeVector3"),
                        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                        ("ConstantFloat", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat1", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat2", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat3", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat4", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat5", "omni.graph.nodes.ConstantFloat"),
                        ("ConstantFloat6", "omni.graph.nodes.ConstantFloat"),
                        ("ToDouble", "omni.graph.nodes.ToDouble"),
                        ("ROS2Context","omni.isaac.ros2_bridge.ROS2Context"),
                        ("ROS2Subscriber","omni.isaac.ros2_bridge.ROS2Subscriber"),
                        ("ROS2Publisher","omni.isaac.ros2_bridge.ROS2Publisher"), # Optional publisher
                        ("OnImpulseEvent","omni.graph.action.OnImpulseEvent"),
                        ("Minimum","omni.graph.nodes.Minimum"),
                        ("Maximum","omni.graph.nodes.Maximum"),
                        ("Multiply","omni.graph.nodes.Multiply"),
                        ("Divide","omni.graph.nodes.Divide"),
                        ("Add","omni.graph.nodes.Add"),
                        ("Subtract","omni.graph.nodes.Subtract"),
                    ],
                    og.Controller.Keys.CONNECT: [ 
                        ("BreakVector3.outputs:x", "MakeVector3.inputs:x"),
                        ("BreakVector3.outputs:y", "MakeVector3.inputs:y"),
                        ("ReadPrimAttribute.outputs:value", "ToDouble.inputs:value"),
                        ("ToDouble.outputs:converted", "BreakVector3.inputs:tuple"),
                        ("MakeVector3.outputs:tuple", "WritePrimAttribute.inputs:value"),
                        ("OnPlaybackTick.outputs:tick", "ROS2Subscriber.inputs:execIn"),
                        ("OnImpulseEvent.outputs:execOut", "ROS2Publisher.inputs:execIn"),
                        ("ROS2Subscriber.outputs:execOut", "WritePrimAttribute.inputs:execIn"),
                        ("ROS2Context.outputs:context", "ROS2Subscriber.inputs:context"),
                        ("ROS2Context.outputs:context", "ROS2Publisher.inputs:context"),
                        ("ConstantFloat.inputs:value", "Minimum.inputs:b"),
                        ("ConstantFloat1.inputs:value", "Maximum.inputs:b"),
                        ("ConstantFloat2.inputs:value", "Multiply.inputs:b"),
                        ("ConstantFloat3.inputs:value", "Divide.inputs:b"),
                        ("ConstantFloat4.inputs:value", "Add.inputs:b"),
                        ("ConstantFloat5.inputs:value", "Subtract.inputs:b"),
                        #("ConstantFloat6.inputs:value", "")
                        #("ROS2Subscriber.outputs:data", "Minimum.inputs:a"),
                        ("Minimum.outputs:minimum", "Maximum.inputs:a"),
                        ("Maximum.outputs:maximum", "Subtract.inputs:a"),
                        ("Subtract.outputs:difference", "Divide.inputs:a"),
                        ("Divide.outputs:result", "Multiply.inputs:a"),
                        ("Multiply.outputs:product", "Add.inputs:a"),
                        ("Add.outputs:sum", "MakeVector3.inputs:z"),
                    ],
                    og.Controller.Keys.SET_VALUES: [
                        ("ConstantFloat.inputs:value", p_max_value),
                        ("ConstantFloat1.inputs:value", p_min_value),
                        ("ConstantFloat2.inputs:value", p_max_degree - p_min_degree),
                        ("ConstantFloat3.inputs:value", p_max_value - p_min_value),
                        ("ConstantFloat4.inputs:value", p_min_degree),
                        ("ConstantFloat5.inputs:value", p_min_value),
                        ("ConstantFloat6.inputs:value", 0.3),
                        ("ReadPrimAttribute.inputs:prim", p_mesh_path),
                        ("ReadPrimAttribute.inputs:name", "xformOp:rotateXYZ"),
                        ("WritePrimAttribute.inputs:prim", p_mesh_path),
                        ("WritePrimAttribute.inputs:name", "xformOp:rotateXYZ"),
                        ("ROS2Subscriber.inputs:messageName", "Float64"),
                        ("ROS2Subscriber.inputs:messagePackage", "std_msgs"),
                        ("ROS2Subscriber.inputs:messageSubfolder", "msg"),
                        ("ROS2Publisher.inputs:messageName", "Float64"),
                        ("ROS2Publisher.inputs:messagePackage", "std_msgs"),
                        ("ROS2Publisher.inputs:messageSubfolder", "msg"),
                    ],
                },
            )
            # print([x.get_name() for x in dictionary["ROS2Subscriber"].get_attributes()])
            # print(dictionary["ROS2Subscriber"].get_attribute_exists("outputs:data"))
            og.Controller.edit(my_omnigraph,{og.Controller.Keys.CONNECT: [(self.graph_path+"/ROS2Subscriber.outputs:data", ("inputs:a",self.graph_path+"/Minimum"))]})
            og.Controller.edit(my_omnigraph,{og.Controller.Keys.CONNECT: [(self.graph_path+"/ConstantFloat6.inputs:value", ("inputs:data",self.graph_path+"/ROS2Publisher"))]})

    def gasToDegree(self, pressure_value):
        return ((pressure_value - self.min_value) / (self.max_value - self.min_value)) * (self.max_degree - self.min_degree) + self.min_degree

    def setGaugeValue(self, value):
        if self.manual:
            node_path = self.graph_path + "/MyInput"
            # print(f"[DEBUG] Node Path: {node_path}")
            my_attribute = og.Controller.attribute("inputs:value", og.Controller.node(node_path))
            # print(f"[DEBUG] Attribute: {my_attribute}")
            #set_degree = self.gasToDegree(value)
            og.DataView.set(my_attribute, float(value))
            node_path = self.graph_path + "/OnImpulseEvent"
            my_attribute = og.Controller.attribute("state:enableImpulse", og.Controller.node(node_path))
            og.DataView.set(my_attribute, True)
        print(f"Setting {self.graph_path} to {value} MPa")
    def getGaugeValue(self):
        if self.manual:
            node_path = self.graph_path + "/MyInput"
            # print(f"[DEBUG] Node Path: {node_path}")
            my_attribute = og.Controller.attribute("inputs:value", og.Controller.node(node_path))
            # print(f"[DEBUG] Attribute: {my_attribute}")
            value = og.DataView.get(my_attribute)
            return value if value is not None else 0.0

class MyValveHandle:
    #In progress
    mesh_path = ""
    min_degree = 4
    max_degree = 268
    min_value = 0
    max_value = 1
    axis = 1
    graph_path = f"/World/ROS_Valves/Handle_"
    # "/Root/Gauge/Center/mesh_Pointer"

    def __init__(self, id, p_mesh_path, p_axis, p_min_value = 0, p_max_value = 1, p_min_degree = 4, p_max_degree = 268):
        self.mesh_path = p_mesh_path
        self.min_value = p_min_value
        self.max_value = p_max_value
        self.min_degree = p_min_degree
        self.max_degree = p_max_degree
        self.mesh_path = p_mesh_path
        self.axis = p_axis


        self.graph_path = f"/World/ROS_Gauges/Gauge_{id}"
        (my_omnigraph, nodes, _, dictionary) = og.Controller.edit(
            {"graph_path": self.graph_path, 
            "evaluator_name": "execution",
            "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_SIMULATION,},
            {
                og.Controller.Keys.CREATE_NODES: [
                ],
                og.Controller.Keys.CONNECT: [
                ],
                og.Controller.Keys.SET_VALUES: [
                ],
            },
        )
        og.Controller.edit(my_omnigraph,{og.Controller.Keys.CONNECT: [(self.graph_path+"/ROS2Subscriber.outputs:data", ("inputs:a",self.graph_path+"/Minimum"))]})