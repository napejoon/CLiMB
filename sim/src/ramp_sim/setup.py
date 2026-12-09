from glob import glob

from setuptools import setup

pkg = 'ramp_sim'

setup(
    name=pkg,
    version='0.1.0',
    packages=[pkg],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + pkg]),
        ('share/' + pkg, ['package.xml']),
        ('share/' + pkg + '/launch', glob('launch/*.py')),
        ('share/' + pkg + '/config', glob('config/*.yaml')),
        ('share/' + pkg + '/urdf', glob('urdf/*')),
        ('share/' + pkg + '/worlds', glob('worlds/*.world')),
        ('share/' + pkg + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='napejoon',
    maintainer_email='napejoon@users.noreply.github.com',
    description='Graded slope cost demo (Gazebo + Nav2)',
    license='MIT',
    entry_points={'console_scripts': [
        'cost_map_node = ramp_sim.cost_map_node:main',
        'gt_tf_node    = ramp_sim.gt_tf_node:main',
        'gen_world     = ramp_sim.gen_world:main',
        'plan_probe    = ramp_sim.plan_probe:main',
        'drive_probe   = ramp_sim.drive_probe:main',
        'stuck_probe   = ramp_sim.stuck_probe:main',
    ]},
)
