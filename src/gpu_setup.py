import tensorflow as tf


def configure_gpu():

    gpus = tf.config.list_physical_devices('GPU')

    if gpus:

        try:

            for gpu in gpus:

                tf.config.experimental.set_memory_growth(
                    gpu,
                    True
                )

            print("GPU Enabled")

        except RuntimeError as e:

            print(e)

    else:

        print("CPU Enabled")