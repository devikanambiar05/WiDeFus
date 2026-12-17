import numpy as np
import pytest

from comparison.methods.base import (
    Method,
    create_method,
)


def test_identity_method_returns_input_unchanged():
    theta = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    method = create_method("identity")
    result = method.extract_human(theta, fs=500.0)

    np.testing.assert_array_equal(result, theta)
    assert result.shape == theta.shape

    result_with_aux = method.extract_human(theta, fs=500.0, aux={})
    np.testing.assert_array_equal(result_with_aux, theta)


def test_method_interface_is_abstract():
    with pytest.raises(TypeError):
        Method()


def test_unknown_method_raises_error():
    with pytest.raises(KeyError):
        create_method("does_not_exist")
