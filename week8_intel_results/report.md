
# Intel Image Classification — Customization Report

## Design and Experimental Controls

This project evaluated custom activations, layers, losses, and metrics on the Intel Image Classification dataset. The six classes were buildings, forest, glacier, mountain, sea, and street. A fixed seed of 42 was used, with 10% of the provided training data reserved as a stratified validation set and the official test set retained separately.

The baseline CNN used deterministic ImageNet-normalized preprocessing. The augmented CNN used random resized crops and horizontal flips. The custom network used Swish activation with ResidualConv and squeeze-and-excitation blocks. ResNet-18 was evaluated with both a frozen backbone and full fine-tuning.

The activation, loss, and layer ablations used the same split, seed, optimizer, batch size, and epoch budget. Validation macro-F1 was used for checkpoint and deployment-model selection. Throughput is hardware-specific.

## Main Results

The baseline CNN achieved a test accuracy of 82.53% and test macro-F1 of 82.56%.

The shared Swish CE custom reference achieved a test accuracy of 82.00% and test macro-F1 of 82.05%.

The model selected by validation macro-F1 was **ResNet18 FineTune**, with validation macro-F1 of 94.32%, test accuracy of 93.57%, test macro-F1 of 93.71%, 11,179,590 trainable parameters, and measured active-device throughput of 746.68 images/second.

## Activation Ablation

The best activation configuration by validation macro-F1 was **Swish CE**, at 83.40%. The result should be interpreted together with throughput because activation functions can affect both optimization behavior and inference cost.

## Loss Ablation

The best loss configuration by validation macro-F1 was **Swish CE**, at 83.40%. Standard cross-entropy, label smoothing, and focal loss were compared while holding the architecture and training procedure constant.

## Layer Ablation

The best layer configuration by validation macro-F1 was **Swish Plain**, at 85.40%. This comparison indicates whether ResidualConv + SE provided enough benefit to justify their additional computation and parameters.

## Error Analysis

The largest observed confusion was glacier predicted as mountain (55 images).

The representative-error images should be inspected for patterns involving texture, lighting, horizon placement, and mixed scene content. These are qualitative interpretations rather than directly measured causal explanations.

## Deployment Recommendation

The deployment candidate was selected using validation macro-F1 before examining the official test result. Model choice should balance accuracy, macro-F1, parameter count, and inference speed for the target field device. The TorchScript export was verified against eager-mode predictions.

The exported model is 42.838 MB and the measured CPU throughput is 35.40 images/second in the current runtime.

## Proposed Improvements

Future experiments should use multiple random seeds, stronger augmentation, additional pretrained backbones, quantization, pruning, and direct latency measurements on the intended hardware. Multiple seeds would help determine whether small ablation differences are stable.

## Conclusion

The experiment demonstrates the value of controlled customization rather than judging a model only by a single accuracy number. The final recommendation should reflect the measured accuracy/robustness trade-off and the resource constraints of the deployment environment.

