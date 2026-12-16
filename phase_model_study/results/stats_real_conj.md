| Method | Params | One | Two | Three | Six | Mean | vs identity | Beats identity |
|---|---|---|---|---|---|---|---|---|
| identity | `{}` | 0.304 | 0.355 | 0.274 | 0.317 | 0.312 |  |  |
| bandpass | `{"f_hi": 80, "f_lo": 2}` | 0.257 | 0.295 | 0.267 | 0.268 | 0.272 | -0.041 (0/4) | no |
| bandpass | `{"f_hi": 200, "f_lo": 60}` | 0.192 | 0.269 | 0.214 | 0.281 | 0.239 | -0.074 (0/4) | no |
