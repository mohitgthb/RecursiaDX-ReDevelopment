/**
 * ML Service - Bridge between Node.js backend and Python ML API
 * 
 * This service handles communication with the Python Flask ML API.
 * It sends images for tumor prediction and retrieves analysis results.
 * 
 * Architecture:
 * Node.js Backend (Express) <--> MLService <--> Python ML API (Flask)
 * 
 * The ML API performs:
 * - Image preprocessing and normalization
 * - Tumor classification using deep learning models
 * - Heatmap generation for visualization
 * - Confidence scoring and risk assessment
 */

import fetch from 'node-fetch';
import FormData from 'form-data';
import fs from 'fs';

// ML API endpoint (Python Flask server)
const ML_API_URL = process.env.ML_API_URL || 'http://localhost:5000';

class MLService {
  /**
   * Predict tumor presence in a single medical image
   * 
   * @param {string} imagePath - Filesystem path to the image
   * @param {string} filename - Original filename for tracking
   * @returns {Promise<Object>} Prediction result with confidence scores
   */
  static async predictImage(imagePath, filename) {
    try {
      // Create multipart form data for image upload
      const formData = new FormData();
      formData.append('image', fs.createReadStream(imagePath), filename);

      // Send image to ML API for inference
      const response = await fetch(`${ML_API_URL}/predict`, {
        method: 'POST',
        body: formData,
        timeout: 30000 // 30 second timeout for single image
      });

      if (!response.ok) {
        throw new Error(`ML API error: ${response.status} ${response.statusText}`);
      }

      const result = await response.json();
      
      if (!result.success) {
        throw new Error(result.error || 'ML prediction failed');
      }

      return {
        success: true,
        prediction: result.prediction,
        metadata: result.metadata
      };
    } catch (error) {
      console.error('❌ ML prediction error:', error.message);
      return {
        success: false,
        error: error.message,
        prediction: null
      };
    }
  }

  /**
   * Predict tumor presence in multiple images (batch processing)
   * 
   * More efficient than individual predictions when processing multiple images.
   * The ML API processes all images in a single request.
   * 
   * @param {Array<Object>} imagePaths - Array of {path, filename} objects
   * @returns {Promise<Object>} Batch prediction results with summary statistics
   */
  static async batchPredict(imagePaths) {
    try {
      const formData = new FormData();
      
      // Attach all images to the form data
      imagePaths.forEach(({ path, filename }) => {
        formData.append('images', fs.createReadStream(path), filename);
      });

      // Send batch request to ML API
      const response = await fetch(`${ML_API_URL}/batch_predict`, {
        method: 'POST',
        body: formData,
        timeout: 60000 // 60 second timeout for batch processing
      });

      if (!response.ok) {
        throw new Error(`ML API error: ${response.status} ${response.statusText}`);
      }

      const result = await response.json();
      
      if (!result.success) {
        throw new Error(result.error || 'Batch ML prediction failed');
      }

      return {
        success: true,
        predictions: result.results, // Note: API returns 'results' not 'predictions'
        summary: {
          total_images: result.total_images,
          successful_predictions: result.successful_predictions,
          total_processing_time: result.total_processing_time
        },
        metadata: result.metadata || {}
      };
    } catch (error) {
      console.error('❌ Batch ML prediction error:', error.message);
      return {
        success: false,
        error: error.message,
        predictions: []
      };
    }
  }

  /**
   * Check if the ML API is healthy and responsive
   * 
   * @returns {Promise<Object>} Health status and API details
   */
  static async checkHealth() {
    try {
      const response = await fetch(`${ML_API_URL}/health`, {
        timeout: 5000
      });

      if (!response.ok) {
        throw new Error(`Health check failed: ${response.status}`);
      }

      const result = await response.json();
      return {
        healthy: true,
        details: result
      };
    } catch (error) {
      return {
        healthy: false,
        error: error.message
      };
    }
  }

  /**
   * Get information about the loaded ML model
   * 
   * Returns model architecture, version, and capabilities.
   * Useful for debugging and documentation.
   * 
   * @returns {Promise<Object>} Model information
   */
  static async getModelInfo() {
    try {
      const response = await fetch(`${ML_API_URL}/model_info`, {
        timeout: 5000
      });

      if (!response.ok) {
        throw new Error(`Model info failed: ${response.status}`);
      }

      const result = await response.json();
      return {
        success: true,
        modelInfo: result
      };
    } catch (error) {
      return {
        success: false,
        error: error.message
      };
    }
  }
}

export default MLService;