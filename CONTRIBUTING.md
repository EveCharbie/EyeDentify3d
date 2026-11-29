# Contributing to EyeDentify3D

Thank you for your interest in contributing to `EyeDentify3D`! Contributions of all kinds are welcome: 
- bug reports (via GitHub issues)
- feature requests (via GitHub issues or email at eve.charbie@gmail.com)
- support for new eye-trackers (via GitHub issues or email at eve.charbie@gmail.com), 
- documentation improvements (via GitHub pull requests)
- code (via GitHub pull requests).

By participating in this project, you agree to adhere to our [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs and asking questions

Please use the [GitHub issues](https://github.com/EveCharbie/EyeDentify3d/issues) to report bugs, ask questions, or suggest new features. 
Before opening a new issue, please check that it has not already been reported.

When reporting a bug, please include:
- The version of `EyeDentify3D` you are using (`python -c "import eyedentify3d; print(eyedentify3d.__version__)"`), your
  Python version, and your operating system.
- The eye-tracker the data comes from (e.g., HTC Vive Pro, Pico Neo 3 Pro, Pupil Invisible, Tobii Pro Glasses 3).
- A minimal code snippet reproducing the problem, and the full error message.
- If possible, a small data file (or a portion of it) on which the problem happens. Please make sure that you are
  allowed to share this data and that it does not contain identifying information about participants.


## Making changes

### Code style
- The code is formatted with [black](https://github.com/psf/black) using a line length of 120 characters. Please run
  the following command before committing (this is checked automatically on each pull request):
    ```bash
    black . -l120 --exclude "external/*"
    ```
- Please write docstrings for new functions and classes, following the style used in the code base.
- Please use explicit variable names and add type hints to function signatures.
- Edge cases (e.g., trials without any event, very short trials, NaNs in the data) should be handled explicitly.

### Tests
All new features and bug fixes should come with tests. The tests are located in the `tests` folder and are run with
[pytest](https://docs.pytest.org/):
```bash
pytest tests
```

When writing tests, please:
- Prefer functional tests on real data (from `examples/data`) or on synthetic data built with `ReducedData` (see
  `tests/test_trial_boundaries.py` for an example) rather than mock objects.
- Check that the expected error messages are raised using `pytest.raises(..., match="...")`.

The plot tests (`tests/test_plots.py`) compare the generated figures to reference images using
[pytest-mpl](https://github.com/matplotlib/pytest-mpl). The reference images must be generated on a Mac computer. If  your changes modify the figures, 
please mention it in your pull  request so that the reference images can be updated.

### Adding support for a new eye-tracker
Support for a new eye-tracker is added by creating a new data parser in `eyedentify3d/data_parsers/`. The new class
should inherit from `Data` (`eyedentify3d/data_parsers/abstract_data.py`) and implement its abstract methods:
`_check_validity`, `_set_time_vector`, `_discard_data_out_of_range`, `_set_eye_openness`, `_set_eye_direction`,
`_set_head_angles`, and `_set_data_invalidity`. Please also:
- Export the new class in `eyedentify3d/__init__.py` (import it and add it to `__all__`).
- Add an example script in the `examples` folder, together with a small data file in `examples/data`.
- Add tests for the new parser in the `tests` folder.

### Documentation
The documentation is built with [Jupyter Book](https://jupyterbook.org/) from the `docs` folder. If your changes
affect the behavior of the package or add a new feature, please update the documentation accordingly. You can build it
locally with:
```bash
pip install 'jupyter-book<1.0'
jupyter-book build docs
```

## Submitting a pull request

1. Push your branch to your fork and open a pull request on the
   [EyeDentify3D repository](https://github.com/EveCharbie/EyeDentify3d/pulls).
2. Describe what your pull request does and why. If it fixes an issue, please reference it (e.g., `Fixes #40`).
3. Before submitting, please make sure that:
    - [ ] The code is formatted with `black . -l120`.
    - [ ] All the tests pass (`pytest tests`).
    - [ ] New features and bug fixes are covered by tests.
    - [ ] The documentation is updated if needed.

The tests and the formatting are checked automatically on each pull request. Your pull request will be reviewed, and you 
might be asked to make changes before merging it.

## License

By contributing to `EyeDentify3D`, you agree that your contributions will be licensed under the
[MIT License](LICENSE) of the project.
