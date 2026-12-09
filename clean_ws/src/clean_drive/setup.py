from setuptools import find_packages, setup

package_name = 'clean_drive'

setup(
    name=package_name,
    version='0.4.0',
    packages=find_packages(exclude=['test', 'test.*']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='clean_ws',
    maintainer_email='clean_ws@example.com',
    description='clean_ws driving layer: one folder per node (drive_core)',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'drive_core = clean_drive.drive_core.node:main',
        ],
    },
)
