import unittest
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln
from scipy.stats import f as f_distribution, t as t_distribution

from statjax import OLS, Ridge
from statjax.glm import BernoulliGLM, NormalGLM, PoissonGLM
from statjax.glm.glm import glm_fit
from statjax.tables import HTMLRenderer, LaTeXRenderer, LineLocation, RegressionTable


class TableTests(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(8.0).reshape(-1, 1)
        self.y = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 4.0, 7.0])

    def test_intervals_render_without_standard_errors(self):
        model = SimpleNamespace(
            X=pd.DataFrame({"Intercept": np.ones(8), "x": self.X.ravel()}),
            y=pd.DataFrame({"y": self.y}),
            beta=jnp.array([1.0, 0.5]),
            ci=jnp.array([[0.1, 0.2], [1.9, 0.8]]),
        )
        model.predict = lambda X: X.values @ model.beta
        table = RegressionTable(model)
        table.show_confidence_intervals(True)
        for render in (table.render_html, table.render_latex):
            with self.subTest(render=render.__name__):
                result = render()
                self.assertIn("0.100", result)
                self.assertIn("1.900", result)
                self.assertIn("0.200", result)
                self.assertIn("0.800", result)

    def test_missing_intervals_raise_only_when_requested(self):
        ols = OLS().fit(self.X, self.y)
        ridge = Ridge(1).fit(self.X, self.y)
        ols_table = ols.summary()
        np.testing.assert_allclose(ols_table.model_data[0]["conf_int_low_values"], ols.ci[0])
        np.testing.assert_allclose(ols_table.model_data[0]["conf_int_high_values"], ols.ci[1])
        table = RegressionTable([ols, ridge])
        table.render_html()
        table.render_latex()
        table.show_confidence_intervals(True)
        for render in (table.render_html, table.render_latex):
            with self.subTest(render=render.__name__):
                with self.assertRaisesRegex(ValueError, r"unavailable for model\(s\): 2"):
                    render()

    def test_degrees_of_freedom_and_adjusted_r2(self):
        for intercept in (True, False):
            with self.subTest(intercept=intercept):
                model = OLS().fit(self.X, self.y, add_intercept=intercept)
                data = model.summary().model_data[0]
                rank = np.linalg.matrix_rank(model.X.values)
                total = np.sum((self.y - self.y.mean()) ** 2) if intercept else np.sum(self.y ** 2)
                expected = 1 - np.sum(np.asarray(model.resid) ** 2) / total * (
                    len(self.y) - int(intercept)
                ) / (len(self.y) - rank)
                self.assertEqual(data["df_model"], rank - int(intercept))
                self.assertEqual(data["df_resid"], len(self.y) - rank)
                self.assertAlmostEqual(float(data["r2_adj"]), expected)
                self.assertAlmostEqual(model.r2_adj, expected)
                self.assertIsNone(data["pseudo_r2"])
                sse = np.sum(np.asarray(model.resid) ** 2)
                expected_f = ((total - sse) / data["df_model"]) / (sse / data["df_resid"])
                self.assertAlmostEqual(float(data["f_statistic"]), expected_f)
                self.assertAlmostEqual(
                    float(data["f_p_value"]),
                    f_distribution.sf(expected_f, data["df_model"], data["df_resid"]),
                )
                expected_p = 2 * t_distribution.sf(
                    np.abs(np.asarray(model.beta) / np.asarray(model.se)), data["df_resid"]
                )
                np.testing.assert_allclose(data["p_values"], expected_p, rtol=1e-6)

    def test_bernoulli_mcfadden_uses_probability_likelihood(self):
        y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        model = BernoulliGLM().fit(self.X, y)
        predictions = np.asarray(model.predict(self.X))
        fitted_nll = -np.sum(y * np.log(predictions) + (1 - y) * np.log(1 - predictions))
        mean = y.mean()
        null_nll = -np.sum(y * np.log(mean) + (1 - y) * np.log(1 - mean))
        table = model.summary()
        self.assertAlmostEqual(float(model.nll), fitted_nll, places=6)
        self.assertAlmostEqual(float(table.model_data[0]["pseudo_r2"]), 1 - fitted_nll / null_nll, places=6)
        self.assertIn("McFadden", table.render_html())
        self.assertIn("McFadden", table.render_latex())

    def test_poisson_zero_counts_and_mcfadden(self):
        y = np.array([0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 5.0])
        model = PoissonGLM().fit(self.X, y)
        self.assertTrue(bool(model.converged))
        self.assertTrue(np.all(np.isfinite(model.beta)))
        null_nll = -np.sum(y * np.log(y.mean()) - y.mean() - gammaln(y + 1))
        self.assertAlmostEqual(
            float(model.summary().model_data[0]["pseudo_r2"]),
            1 - float(model.nll) / null_nll,
            places=6,
        )

    def test_normal_mcfadden_uses_null_model_scale(self):
        model = NormalGLM().fit(self.X, self.y)
        variance = np.var(self.y)
        null_nll = len(self.y) / 2 * (np.log(2 * np.pi * variance) + 1)
        self.assertAlmostEqual(
            float(model.summary().model_data[0]["pseudo_r2"]),
            1 - float(model.nll) / null_nll,
            places=5,
        )

    def test_glm_iteration_limit_is_not_convergence(self):
        model = PoissonGLM()
        X = jnp.ones((4, 1))
        y = jnp.array([0.0, 1.0, 2.0, 3.0])
        result = glm_fit(
            X, y, model.link, model.inverse_link, model.error_distribution,
            (), epochs=1, initializer=model.initializer,
        )
        self.assertFalse(bool(result["converged"]))


if __name__ == "__main__":
    unittest.main()


@pytest.fixture
def two_model_table():
    x = np.arange(6.0)
    y = pd.DataFrame({"outcome": [1.0, 1.8, 3.2, 3.9, 5.2, 5.8]})
    first = OLS().fit(pd.DataFrame({"feature_a": x}), y)
    second = OLS().fit(pd.DataFrame({"feature_b": x**2}), y)
    return RegressionTable([first, second])


def test_table_customization_is_reflected_in_both_formats(two_model_table):
    table = two_model_table
    table.title("Results")
    table.table_label = "tab:results"
    table.custom_columns(["Linear", "Quadratic"])
    table.show_model_numbers(False)
    table.significance_levels([0.05, 0.2, 0.1])
    table.significant_digits(2)
    table.show_degrees_of_freedom(False)
    table.rename_covariates({"feature_a": "first_variable"})
    table.covariate_order(["feature_a", "feature_b"])
    table.cov_spacing = 2
    table.custom_note_label("Notes")
    table.add_custom_notes(["custom_note", "second note"])
    table.append_notes(False)
    table.scientific_notation = False
    for location in LineLocation:
        table.add_line(f"line_{location.value}", ["one", "two"], location.value)

    html = table.render_html()
    latex = table.render_latex(escape=True, only_tabular=False, insert_empty_rows=True)
    assert "Results" in html and r"\caption{Results}" in latex
    assert "Linear" in html and "Quadratic" in latex
    assert "first_variable" in html and r"first\_variable" in latex
    assert "custom_note" in html and r"custom\_note" in latex
    assert "line_ht" in html and "line_fb" in latex
    assert 'padding-bottom:2em' in html and r"\\[2em]" in latex
    assert "(1)" not in html
    assert table._repr_html_() == html
    table.reset_covariate_order()
    assert table.cov_names == ["Intercept", "feature_a", "feature_b"]


def test_column_groups_header_and_dependent_variable_controls(two_model_table):
    table = two_model_table
    table.custom_columns(["Combined"], [2])
    assert "Combined" in table.render_html()
    assert r"\multicolumn{2}{c}{Combined}" in table.render_latex()
    table.custom_columns("All models")
    assert "All models" in table.render_html()
    assert "All models" in table.render_latex()
    table.dependent_variable_name("response")
    assert table.render_html().count("(response)") == 2
    assert "response" in table.render_latex()
    table.show_header(False)
    html = table.render_html()
    latex = table.render_latex(only_tabular=False)
    assert "All models" not in html and html.startswith("<table") and html.endswith("</table>")
    assert "All models" not in latex and r"\begin{tabular}" in latex and r"\end{tabular}" in latex
    assert "All models" not in table.render_latex()


def test_table_options_validate_inputs(two_model_table):
    table = two_model_table
    with pytest.raises(AssertionError):
        table.custom_columns(["only one"])
    with pytest.raises(AssertionError):
        table.custom_columns(["wrong"], [1])
    with pytest.raises(AssertionError):
        table.significance_levels([0.1, 0.05])
    with pytest.raises(AssertionError):
        table.significant_digits(10)
    with pytest.raises(AssertionError):
        table.covariate_order(["missing"])
    with pytest.raises(AssertionError):
        table.add_line("wrong", ["only one"])


def test_table_formatting_significance_precision_and_missing_covariates(two_model_table):
    table = two_model_table
    table.model_data[0]["resid_std_err"] = 1.25
    table.show_precision = False
    table.cov_spacing = "1px"
    html = table.render_html()
    latex = table.render_latex()
    assert "Residual Std. Error" in html and "1.250" in latex
    assert "padding-bottom:1px" in html and r"\\[1px]" in latex
    table.show_precision = True
    assert "feature_a" in table.render_html()
    assert "feature_b" in table.render_latex()

    renderer = HTMLRenderer(table)
    assert renderer.get_sig_icon(None) == ""
    assert renderer.get_sig_icon(0.2) == ""
    assert renderer.get_sig_icon(0.08) == "*"
    assert renderer.get_sig_icon(0.03) == "**"
    assert renderer.get_sig_icon(0.001) == "***"
    assert renderer._float_format(None) == ""
    assert "e" in renderer._float_format(0.00001)
    assert renderer._generate_cov_spacing() == "1px"
    with pytest.raises(AttributeError):
        getattr(renderer, "not_a_table_option")
    table.show_stars = False
    assert renderer.get_sig_icon(0.001) == ""
    assert LaTeXRenderer(table)._generate_cov_spacing() == "1px"
    table.cov_spacing = None
    assert renderer._generate_cov_spacing() is None


def test_table_can_hide_footer(two_model_table):
    two_model_table.show_footer = False
    html = two_model_table.render_html()
    latex = two_model_table.render_latex(only_tabular=False)
    assert "Observations" not in html and html.endswith("</table>")
    assert "Observations" not in latex and r"\end{tabular}" in latex and r"\end{table}" in latex


def test_table_handles_saturated_models_and_invalid_intervals():
    model = SimpleNamespace(
        X=pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}),
        y=pd.DataFrame({"y": [1.0, 2.0]}),
        beta=jnp.array([0.5, 1.5]),
        se=jnp.array([0.1, 0.2]),
        AIC=3.0,
        BIC=4.0,
    )
    model.predict = lambda X: X.values @ model.beta
    table = RegressionTable(model)
    data = table.model_data[0]
    assert data["f_statistic"] is None
    assert data["p_values"] is None
    assert data["r2_adj"] is None
    assert "AIC" in table.render_html() and "BIC" in table.render_latex()
    model.ci = jnp.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="Expected confidence intervals"):
        RegressionTable(model)
