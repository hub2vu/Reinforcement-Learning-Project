from setuptools import find_packages, setup

package_name = 'clean_drivers'

setup(
    name=package_name,
    version='0.3.1',
    packages=find_packages(exclude=['test', 'test.*']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='clean_ws',
    maintainer_email='clean_ws@example.com',
    description='clean_ws driver layer: one folder per node (vesc_bridge, estop_keyboard, camera)',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'vesc_bridge = clean_drivers.vesc_bridge.node:main',
            'estop_keyboard = clean_drivers.estop_keyboard.node:main',
            'camera_node = clean_drivers.camera.node:main',
        ],
    },
)
