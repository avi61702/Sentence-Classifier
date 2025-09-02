"""
Flask API Server for Sentence Classification
Provides REST endpoints for the React frontend to interact with the classifier.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import speech_recognition as sr
import tempfile
import os
from sentence_classifier import SentenceClassifier
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Initialize the classifier
classifier = SentenceClassifier()
logger.info("Sentence classifier initialized successfully")

@app.route('/', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'message': 'Sentence Classification API is running',
        'version': '1.0.0'
    })

@app.route('/classify', methods=['POST'])
def classify_sentences():
    """
    Classify sentences endpoint.
    Expects JSON with 'sentences' array or single 'sentence' string.
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        sentences = []
        
        # Handle both single sentence and multiple sentences
        if 'sentence' in data:
            sentences = [data['sentence']]
        elif 'sentences' in data:
            sentences = data['sentences']
        else:
            return jsonify({'error': 'No sentences provided. Use "sentence" or "sentences" field'}), 400
        
        # Validate sentences
        if not sentences or not all(isinstance(s, str) and s.strip() for s in sentences):
            return jsonify({'error': 'Invalid sentences provided'}), 400
        
        # Classify sentences
        results = classifier.classify_sentences(sentences)
        
        logger.info(f"Classified {len(sentences)} sentences successfully")
        
        return jsonify({
            'success': True,
            'results': results,
            'total_sentences': len(sentences)
        })
        
    except Exception as e:
        logger.error(f"Error in classify_sentences: {str(e)}")
        return jsonify({'error': f'Classification failed: {str(e)}'}), 500

@app.route('/classify-voice', methods=['POST'])
def classify_voice():
    """
    Classify sentences from voice input.
    Expects audio file in the request.
    """
    try:
        # Check if audio file is present
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        if audio_file.filename == '':
            return jsonify({'error': 'No audio file selected'}), 400
        
        # Create a temporary file to store the audio
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_audio:
            audio_file.save(temp_audio.name)
            temp_audio_path = temp_audio.name
        
        try:
            # Initialize speech recognition
            recognizer = sr.Recognizer()
            
            # Convert audio to text
            with sr.AudioFile(temp_audio_path) as source:
                audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data)
            
            logger.info(f"Voice recognition successful: {text}")
            
            # Split text into sentences (basic splitting by punctuation)
            import re
            sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
            
            if not sentences:
                return jsonify({'error': 'No valid sentences found in audio'}), 400
            
            # Classify the sentences
            results = classifier.classify_sentences(sentences)
            
            return jsonify({
                'success': True,
                'transcribed_text': text,
                'sentences': sentences,
                'results': results,
                'total_sentences': len(sentences)
            })
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_audio_path):
                os.unlink(temp_audio_path)
        
    except sr.UnknownValueError:
        logger.warning("Speech recognition could not understand audio")
        return jsonify({'error': 'Could not understand the audio. Please speak clearly.'}), 400
    except sr.RequestError as e:
        logger.error(f"Speech recognition service error: {str(e)}")
        return jsonify({'error': f'Speech recognition service error: {str(e)}'}), 500
    except Exception as e:
        logger.error(f"Error in classify_voice: {str(e)}")
        return jsonify({'error': f'Voice classification failed: {str(e)}'}), 500

@app.route('/examples', methods=['GET'])
def get_examples():
    """Get example sentences for testing."""
    examples = {
        'common_sentences': [
            "Time waits for no one.",
            "Water is essential for life.",
            "Be kind to others.",
            "Hard work always pays off.",
            "Education is important for everyone.",
            "The sun rises in the east.",
            "Health is wealth.",
            "Practice makes perfect."
        ],
        'non_common_sentences': [
            "I met Riya in Delhi last week.",
            "My flight was delayed.",
            "I love mangoes more than apples.",
            "John visited Paris in 2023.",
            "We had dinner at that new restaurant.",
            "She completed her project yesterday.",
            "I think this movie is boring.",
            "Our team won the championship last year."
        ]
    }
    
    return jsonify(examples)

@app.route('/batch-classify', methods=['POST'])
def batch_classify():
    """
    Batch classify multiple sets of sentences.
    Useful for processing large amounts of text.
    """
    try:
        data = request.get_json()
        
        if not data or 'batches' not in data:
            return jsonify({'error': 'No batches provided'}), 400
        
        batches = data['batches']
        all_results = []
        
        for batch_idx, batch in enumerate(batches):
            if 'sentences' not in batch:
                continue
                
            results = classifier.classify_sentences(batch['sentences'])
            batch_result = {
                'batch_id': batch_idx,
                'batch_name': batch.get('name', f'Batch {batch_idx + 1}'),
                'results': results,
                'total_sentences': len(results)
            }
            all_results.append(batch_result)
        
        return jsonify({
            'success': True,
            'batches': all_results,
            'total_batches': len(all_results)
        })
        
    except Exception as e:
        logger.error(f"Error in batch_classify: {str(e)}")
        return jsonify({'error': f'Batch classification failed: {str(e)}'}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("Starting Sentence Classification API Server...")
    print("Available endpoints:")
    print("  GET  /              - Health check")
    print("  POST /classify      - Classify text sentences")
    print("  POST /classify-voice - Classify voice input")
    print("  GET  /examples      - Get example sentences")
    print("  POST /batch-classify - Batch classify sentences")
    print("\nServer running on http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
