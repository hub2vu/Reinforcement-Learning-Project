from glob import glob

from setuptools import setup

package_name = 'clean_bringup'

setup(
    name=package_name,
    version='0.3.0',
    packages=[],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='clean_ws',
    maintainer_email='clean_ws@example.com',
    description='clean_ws launch files and profiles',
    license='TODO',
)
