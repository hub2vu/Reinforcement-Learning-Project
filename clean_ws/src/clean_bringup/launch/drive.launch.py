"""Driving node (stage 4). ./run_clean.sh <car|sim> drive [model:=<name>] [record:=true] [providers:=<a,b,...>]

drive_core alone; the drivers (./run_clean.sh <car|sim> drivers) must run as well, or use `all`.
model:=<name> is a folder of <clean_ws>/models ('' = the one named in the profile yaml, drive_core: model).
record:=true keeps what the model saw and answered in <clean_ws>/log/drive_record_<profile>_<time>/ (drive_core/record.py).
providers:=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider runs the model on the Jetson's GPU
('' = the profile yaml; needs the GPU build of ONNX Runtime: tools/install_pydeps.sh --wheel, docs/JETSON_PORTING.md 13).
fp16:=false builds the TensorRT engine in full precision ('' = the profile yaml's tensorrt_fp16).
"""
import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    profile = LaunchConfiguration('profile').perform(context)
    if profile not in ('car', 'sim'):
        raise RuntimeError(f'profile:= must be car or sim, got {profile!r}')
    config = os.path.join(get_package_share_directory('clean_bringup'), 'config', f'{profile}.yaml')
    root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))        # set by run_clean.sh
    overrides = {'models_dir': os.path.join(root, 'models')}
    model = LaunchConfiguration('model').perform(context).strip()
    if model:
        overrides['model'] = model
    providers = [p.strip() for p in LaunchConfiguration('providers').perform(context).split(',') if p.strip()]
    if providers:
        overrides['providers'] = providers
    fp16 = LaunchConfiguration('fp16').perform(context).strip().lower()
    if fp16 not in ('', 'true', 'false'):
        raise RuntimeError(f'fp16:= must be true or false, got {fp16!r}')
    if fp16:
        overrides['tensorrt_fp16'] = fp16 == 'true'
    record = LaunchConfiguration('record').perform(context).strip().lower()
    if record not in ('true', 'false'):
        raise RuntimeError(f'record:= must be true or false, got {record!r}')
    if record == 'true':
        overrides['record_dir'] = os.path.join(root, 'log', f'drive_record_{profile}_{time.strftime("%Y%m%d_%H%M%S")}')
    return [LogInfo(msg=f'[clean] drive profile={profile} model={model or "(profile yaml)"}'
                        + (f' recording to {overrides["record_dir"]}' if record == 'true' else '')),
            # no log file of its own (its lines still go to the launch): a control loop must not wait on the disk
            Node(package='clean_drive', executable='drive_core', name='drive_core', output='screen',
                 parameters=[config, overrides], ros_arguments=['--disable-external-lib-logs'])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('profile', default_value='sim', description='car | sim'),
        DeclareLaunchArgument('model', default_value='', description="folder under models/ ('' = profile yaml)"),
        DeclareLaunchArgument('providers', default_value='', description="ONNX Runtime providers in order, comma separated ('' = profile yaml)"),
        DeclareLaunchArgument('fp16', default_value='', description="TensorRT half precision: true | false ('' = profile yaml)"),
        DeclareLaunchArgument('record', default_value='false',
                              description='true: keep every picture, scan and answer of the model in log/drive_record_<time>/'),
        OpaqueFunction(function=_setup),
    ])
