#include <_stdlib.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// Simple CNN that could learn XOR

double sigmoid(double x) { return 1 / (1 + exp(-x)); }

// Derivative of sigmoid function
double dSigmoid(double x) { return x * (1 - x); }

double init_weight() { return (double)random() / (double)RAND_MAX; }

void suffle(int *array, size_t n)
{
  if (n > 1)
  {
    size_t i;
    for (i = 0; i < n - 1; i++)
    {
      size_t j = i + rand() / (RAND_MAX / (n - i) + 1);
      int t = array[j];

      array[j] = array[i];
      array[i] = t;
    }
  }
}

#define NUM_INPUTS 2
#define NUM_HIDDEN_NODES 2
#define NUM_OUTPUTS 1
#define NUM_TRAINING_SETS 4

int main(void)
{
  const double lr = 0.1f;

  double hiddenLayer[NUM_HIDDEN_NODES];
  double outputLayer[NUM_OUTPUTS];

  double hiddenLayerBias[NUM_HIDDEN_NODES];
  double outputLayerBias[NUM_OUTPUTS];

  double hiddenWeight[NUM_INPUTS][NUM_HIDDEN_NODES];
  double outputWeight[NUM_HIDDEN_NODES][NUM_OUTPUTS];

  double training_inputs[NUM_TRAINING_SETS][NUM_INPUTS] = {
      {0.0f, 0.0f},
      {0.0f, 1.0f},
      {1.0f, 0.0f},
      {1.0f, 1.0f},
  };

  double training_outputs[NUM_TRAINING_SETS][NUM_OUTPUTS] = {
      {0.0f},
      {0.0f},
      {1.0f},
      {1.0f},
  };

  for (int i = 0; i < NUM_INPUTS; i++)
  {
    for (int j = 0; j < NUM_HIDDEN_NODES; j++)
    {
      hiddenWeight[i][j] = init_weight();
    }
  }

  for (int i = 0; i < NUM_HIDDEN_NODES; i++)
  {
    for (int j = 0; j < NUM_OUTPUTS; j++)
    {
      outputWeight[i][j] = init_weight();
    }
  }

  for (int i = 0; i < NUM_OUTPUTS; i++)
  {
    outputLayerBias[i] = init_weight();
  }

  int trainingSetOrder[] = {0, 1, 2, 3};

  int numberOfEpoch = 10000;

  // Train the neural network for a number of epochs
  for (int epoch = 0; epoch < numberOfEpoch; epoch++)
  {
    suffle(trainingSetOrder, NUM_TRAINING_SETS);

    for (int x = 0; x < NUM_TRAINING_SETS; x++)
    {
      int i = trainingSetOrder[x];

      // Forward pass
      // Compute hidden layer activation
      for (int j = 0; j < NUM_HIDDEN_NODES; j++)
      {
        double activation = hiddenLayerBias[j];
        for (int k = 0; k < NUM_INPUTS; k++)
        {
          activation += training_inputs[i][k] * hiddenWeight[k][j];
        }
        hiddenLayer[j] = sigmoid(activation);
      }

      // Compute output layer activation
      for (int j = 0; j < NUM_OUTPUTS; j++)
      {
        double activation = outputLayerBias[j];
        for (int k = 0; k < NUM_HIDDEN_NODES; k++)
        {
          activation += hiddenLayer[k] * outputWeight[k][j];
        }
        outputLayer[j] = sigmoid(activation);
      }

      printf("Input: %g %g   Expected Output: %g   Predicted Output: %g \n",
             training_inputs[i][0], training_inputs[i][1], training_outputs[i][0], outputLayer[0]);

      // Backpropagation
      // Compute changes in the output weights
      double deltaOutput[NUM_OUTPUTS];
      for (int j = 0; j < NUM_OUTPUTS; j++)
      {
        double error = training_outputs[i][j] - outputLayer[j];

        deltaOutput[j] = error * dSigmoid(outputLayer[j]);
      }

      // Compute changes in the hidden weights
      double deltaHidden[NUM_HIDDEN_NODES];
      for (int j = 0; j < NUM_HIDDEN_NODES; j++)
      {
        double error = 0.0f;
        for (int k = 0; k < NUM_OUTPUTS; k++)
        {
          error += deltaOutput[k] * outputWeight[j][k];
        }
        deltaHidden[j] = error * dSigmoid(hiddenLayer[j]);
      }

      // Apply changes in the output weights
      for (int j = 0; j < NUM_OUTPUTS; j++)
      {
        outputLayerBias[j] += deltaOutput[j] * lr;
        for (int k = 0; k < NUM_HIDDEN_NODES; k++)
        {
          outputWeight[k][j] += hiddenLayer[k] * deltaOutput[j] * lr;
        }
      }

      // Apply changes in the hidden weights
      for (int j = 0; j < NUM_HIDDEN_NODES; j++)
      {
        hiddenLayerBias[j] += deltaHidden[j] * lr;
        for (int k = 0; k < NUM_INPUTS; k++)
        {
          hiddenWeight[k][j] += training_inputs[i][k] * deltaHidden[j] * lr;
        }
      }
    }
  }

  // Print Final hidden weights after done training
  fputs("]\nFinal Hidden Weights\n[", stdout);
  for (int j = 0; j < NUM_HIDDEN_NODES; j++)
  {
    fputs("[  ", stdout);
    for (int k = 0; k < NUM_INPUTS; k++)
    {
      printf("%f ", hiddenWeight[k][j]);
    }
    fputs("  ]", stdout);
  }

  fputs("]\nFinal Output Weights\n[", stdout);
  for (int j = 0; j < NUM_OUTPUTS; j++)
  {
    fputs("[  ", stdout);
    for (int k = 0; k < NUM_HIDDEN_NODES; k++)
    {
      printf("%f ", outputWeight[k][j]);
    }
    fputs("  ]", stdout);
  }

  fputs("]\nFinal Hidden Biases\n[", stdout);
  for (int j = 0; j < NUM_HIDDEN_NODES; j++)
  {
    printf("%f ", hiddenLayerBias[j]);
  }

  fputs("]\nFinal Output Biases\n[", stdout);
  for (int j = 0; j < NUM_OUTPUTS; j++)
  {
    printf("%f ", outputLayerBias[j]);
  }

  fputs("  ]", stdout);

  return 0;
}
