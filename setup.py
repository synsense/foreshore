from setuptools import setup

setup(
    name="foreshore",
    version="0.0.1.dev1",
    description="Python package for training a network with Rockpool.",
    url="https://gitlab.com/synsense/thunder-experiments/rockpool_training_pipeline",
    author="Karla Burelo and Vanessa Leite",
    author_email="support@synsense.ai",
    license="Apache-2.0",
    license_files=("LICENSE",),
    install_requires=[
        "rockpool",
        "torch",
        "pytorch_lightning>=2.6.6",
        "tonic>=1.7.0",
        "jsonargparse>=4.52.0",
        "bitstruct>=8.23.0",
        "mlflow>=3.17.1",
    ],
)
