  Start a session                                                                                                          
                                                                                                                           
  python main.py                                                                                                           
  Connects to Gemini, opens your mic, streams with VAD. Ctrl+C to stop. Prints cost report + saves JSON log.               
                                                                                                                           
  Auto-stop after a duration
                                                                                                                           
  python main.py --duration 60                              
  Automatically ends the session after 60 seconds (or any number you want).
                                                                                                                           
  Mute model audio playback
                                                                                                                           
  python main.py --no-playback                              
  Still sends your audio and receives responses, but doesn't play the model's voice through your speakers.
                                                                                                                           
  Adjust VAD sensitivity
                                                                                                                           
  python main.py --vad-threshold 0.3                        
  Lower = more sensitive (catches whispers, but more false positives). Higher = stricter. Default is 0.5. Range 0.0–1.0.
                                                                                                                           
  Custom session name
                                                                                                                           
  python main.py --session-id my_whisper_test               
  Names the log file session_logs/my_whisper_test.json instead of an auto-generated ID.                                    
                                                                                                                           
  View past session reports
                                                                                                                           
  python main.py --report                                   
  Prints an aggregate cost summary across all saved sessions.
                                                                                                                           
  Combine flags freely
                                                                                                                           
  python main.py --duration 30 --no-playback --vad-threshold 0.4 --session-id quick_test