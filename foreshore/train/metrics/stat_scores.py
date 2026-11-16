from typing import Optional
import torch
from torchmetrics.metric import Metric
from foreshore.train.predictions import Predict


def __torch2ts_scalar(cls: Metric) -> Metric:
    """__torch2ts_scalar extends a standard torch metric computation and adds missing functionality
    to process time series.

    ** Non-user-facing **

    Args:
        cls (Metric): A torch metric like ``BinaryAccuracy``, ``MulticlassAccuracy``, ..

    Returns:
        Metric: A torch metric with added time series pre-processing functionality
    """

    class __TimeSeriesMetric(cls):
        """__TimeSeriesMetric preprocesses the output of the network (time series) and produce a
        scalar output."""

        def __init__(
            self, prediction: Optional[Predict] = None, *args, **kwargs
        ) -> None:
            """__init__ the object constructor.

            Args:
                prediction (Prediction): one of the ``Prediction``s. Usually metrics are coupled with certain predictions
            """
            super().__init__(*args, **kwargs)
            self.prediction = prediction

        def update(
            self,
            output: torch.Tensor,
            target: torch.Tensor,
            preds: Optional[torch.Tensor] = None,
        ) -> None:
            """update the ``Metric`` state variables : (fn, fp, tn, tp)
            prediction output makes the timeseries input compatible with the existing torch metrics

            Args:
                output (torch.Tensor): the output of the network
                target (torch.Tensor): the target class dim : (batch, )
                preds: (torch.Tensor): predictions previosuly computed with the output
            """
            if self.prediction is not None:
                pred = self.prediction(output)
            elif preds is not None:
                pred = preds
            else:
                pred = output
            super().update(pred, target)

    return __TimeSeriesMetric
