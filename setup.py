"""
Setup script for the Derivative Analysis library.
"""

from setuptools import setup, find_packages

# Read the long description from README.md
try:
    with open('README.md', 'r', encoding='utf-8') as f:
        long_description = f.read()
except FileNotFoundError:
    long_description = 'Derivative Analysis - Comprehensive option pricing and analysis library'

setup(
    name='derivative_analysis',
    version='0.1.0',
    description='Comprehensive option pricing and analysis library using Black-Scholes-Merton model',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='Derivative Analysis Team',
    author_email='info@derivativeanalysis.com',
    url='https://github.com/derivativeanalysis/derivative_analysis',
    license='MIT',
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        'numpy>=1.21.0',
        'scipy>=1.7.0',
        'matplotlib>=3.4.0',
        'pandas>=1.3.0'
    ],
    extras_require={
        'dev': [
            'pytest>=6.0',
            'jupyter>=1.0.0',
            'notebook>=6.0.0'
        ]
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Financial and Insurance Industry',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Office/Business :: Financial',
        'Topic :: Scientific/Engineering :: Mathematics'
    ],
    python_requires='>=3.8',
    keywords='options pricing derivatives finance black-scholes greeks volatility',
    project_urls={
        'Documentation': 'https://derivativeanalysis.com/docs',
        'Source': 'https://github.com/derivativeanalysis/derivative_analysis',
        'Tracker': 'https://github.com/derivativeanalysis/derivative_analysis/issues'
    }
)