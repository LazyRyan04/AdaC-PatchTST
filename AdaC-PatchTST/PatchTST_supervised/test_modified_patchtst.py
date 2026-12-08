import torch

from layers.PatchTST_backbone import PatchTST_backbone

def main():
    batch_size = 4
    input_length = 96
    prediction_length = 24
    channels = 7

    model = PatchTST_backbone(
        c_in=channels,
        context_window=input_length,
        target_window=prediction_length,
        patch_len=16,
        stride=8,
        n_layers=2,
        d_model=64,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        attn_dropout=0.0,
        use_cross_channel=True,
        cross_channel_heads=4
    )

    x = torch.randn(
        batch_size,
        channels,
        input_length
    )

    model.eval()

    with torch.no_grad():
        output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print(
        "Expected output shape:",
        (batch_size, channels, prediction_length)
    )

    print(
        "Cross-channel layers:",
        len(model.cross_channel.layers)
    )

    assert len(model.cross_channel.layers) == 1

    assert output.shape == (
        batch_size,
        channels,
        prediction_length
    )

    print("Forward-pass test passed.")

    if model.last_fusion_gate is not None:
        print(
            "Fusion gate shape:",
            model.last_fusion_gate.shape
        )

    if model.last_channel_attention is not None:
        if isinstance(
            model.last_channel_attention,
            list
            ):
                print(
                    "Number of cross-channel layers:",
                    len(model.last_channel_attention)
                )

                for layer_index, attention in enumerate(
                    model.last_channel_attention
                ):
                    print(
                        f"Layer {layer_index + 1} "
                        f"attention shape:",
                        attention.shape
                    )

        else:
            print(
                "Channel attention shape:",
                model.last_channel_attention.shape
            )

    target = torch.randn(
    4,
    7,
    24
    )

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    prediction = model(x)
    loss = criterion(prediction, target)

    optimizer.zero_grad()
    loss.backward()

    print("Loss:", loss.item())

    for name, parameter in model.cross_channel.named_parameters():
        if parameter.grad is None:
            print("No gradient:", name)
        else:
            print(
                name,
                "gradient:",
                parameter.grad.abs().mean().item()
            )

    optimizer.step()

    print("Gradient and update test completed.")

    model.train()

    for step in range(100):
        prediction = model(x)

        loss = criterion(
            prediction,
            target
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            print(
                f"Step {step}, loss: {loss.item():.6f}"
            )

            # Compare predictions with and without
    # cross-channel attention.

        # Compare predictions with and without
    # cross-channel attention.

    model.eval()

    with torch.no_grad():

        # Full model
        model.use_cross_channel = True

        prediction_with_cross_channel = model(x)

        # Ablated model
        model.use_cross_channel = False

        prediction_without_cross_channel = model(x)

        # Restore the original setting
        model.use_cross_channel = True

    # Measure how much predictions changed.
    prediction_difference = torch.mean(
        torch.abs(
            prediction_with_cross_channel
            - prediction_without_cross_channel
        )
    )

    # Compare the losses.
    mse_with = criterion(
        prediction_with_cross_channel,
        target
    )

    mse_without = criterion(
        prediction_without_cross_channel,
        target
    )

    print(
        "Average prediction difference:",
        prediction_difference.item()
    )

    print(
        "MSE with cross-channel attention:",
        mse_with.item()
    )

    print(
        "MSE without cross-channel attention:",
        mse_without.item()
    )


if __name__ == "__main__":
    main()