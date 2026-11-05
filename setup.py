'''
The setup.py file is an essential part of packaging and distributing python object.
It is used by setuptools (or distutils in older python version) to define the configuration
of your project, such as its metadata, dependencies and more.
'''

from setuptools import find_packages, setup
from typing import List

def get_requirements() -> List[str]:
    requirement_lst: List[str] = []
    try:
        with open('requirements.txt', 'r') as file:
            lines = file.readlines()
            for line in lines:
                requirement = line.strip()
                if requirement and requirement != '-e .':
                    requirement_lst.append(requirement)
    except FileNotFoundError:
        print("requirements.txt file not found!")
    return requirement_lst

setup(
    name = "networksecurity",
    version = "0.0.1",
    author = "sanjinder",
    author_email="sanjindersde@gmail.com",
    packages=find_packages(),
    install_require=get_requirements()
)