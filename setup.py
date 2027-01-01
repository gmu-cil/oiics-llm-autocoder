from setuptools import setup, find_packages

setup(name='oiics_llm_autocoder',
      version='0.1',
      description='Neural OIICS autocoder for severe injury reports with '
                  'LLM-rewritten narratives; cac_net is adapted from the BLS '
                  'SOII neural autocoder',
      url='https://github.com/gmu-cil/oiics-llm-autocoder',
      packages=find_packages(),
      include_package_data=True,
      install_requires=['tensorflow>=2.16',
                        'keras>=3.0,<3.14',
                        'nltk',
                        'numpy<2.6',
                        'pandas',
                        'scikit-learn',
                        'joblib',
                        'pyyaml',
                        'h5py'])
