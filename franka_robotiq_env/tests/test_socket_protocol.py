from franka_robotiq_env.socket_protocol import JsonLineDecoder, encode_message


def test_decoder_handles_fragmented_messages():
    decoder = JsonLineDecoder()
    payload = encode_message({"type": "tcp_target", "position": [1, 2, 3]})
    assert decoder.feed(payload[:8]) == []
    assert decoder.feed(payload[8:]) == [{"type": "tcp_target", "position": [1, 2, 3]}]


def test_decoder_handles_multiple_messages():
    decoder = JsonLineDecoder()
    payload = encode_message({"type": "gripper_command", "width_m": 0.04}) + encode_message({"type": "state"})
    assert decoder.feed(payload) == [{"type": "gripper_command", "width_m": 0.04}, {"type": "state"}]
