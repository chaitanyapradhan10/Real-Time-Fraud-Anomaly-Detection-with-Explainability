from setuptools import setup, find_packages

setup(
    name="fraud-detection",
    version="1.0.0",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
)
