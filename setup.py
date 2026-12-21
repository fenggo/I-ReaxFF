from setuptools import setup, find_packages, Extension
import numpy

try:
    from Cython.Build import cythonize
except ImportError:  # Cython is optional: the pure-numpy fallback still works
    cythonize = None


'''
install with commond 
  "python setup.py build_ext --inplace"
  "python setup install --user"
or with command
*  version 1.7.9 
  using samples.traj instead of md.traj
*  version 1.7.8 
  Add the dftb calculator.
*  version 1.7.2 
  Correct the usage of batch size.
*  version 1.7.1 
  Remove of dependence of pandas.
*  version 1.7.0 
  Force learning with TensorFlow.
*  version 1.6.2 
  Bus fixes.
*  version 1.6.1 
  Add force learning and PyTorch backend.
*  version 1.6 
  Add a penalty term for translation-invariant.
'''


__version__ = '1.9.0'
install_requires = ['numpy','ase'] # ,'tensorflow','matplotlib','paramiko','argh','scikit-learn','cython']
url = "https://gitee.com/fenggo/I-ReaxFF"

# Cython kernels for the compute-heavy parts of the ASE calculator.  Building
# them is optional: irff.irff falls back to numpy when the extension is absent.
ext_modules = []
if cythonize is not None:
    ext_modules = cythonize(
        [Extension('irff._reaxff_core', ['irff/_reaxff_core.pyx'],
                   include_dirs=[numpy.get_include()]),
         Extension('irff._ad_core', ['irff/_ad_core.pyx'],
                   include_dirs=[numpy.get_include()]),
         Extension('irff._energy_core', ['irff/_energy_core.pyx'],
                   include_dirs=[numpy.get_include()])],
        compiler_directives={'language_level': 3},
        quiet=True,
    )


setup(name="irff",
      version=__version__,
      description="Intelligent Reactive Force Field",
      author="FengGo",
      author_email='fengguo@lcu.edu.cn',
      url=url,
      download_url='{}/archive/{}.tar.gz'.format(url, __version__),
      license="LGPL",
      install_requires=install_requires,
      packages= find_packages(),
      package_data={'': ['*.gen','*.json','*.pyx']},
      ext_modules=ext_modules,
      )


