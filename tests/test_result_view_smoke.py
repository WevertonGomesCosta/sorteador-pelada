from tests._smoke_shared import *


class ResultViewSmokeTestCase(unittest.TestCase):
    def test_compartilhamento_coloca_goleiro_ultimo_com_marcador(self) -> None:
        from ui.result_view import construir_texto_compartilhamento_resultado

        times = [
            [
                ["Ana", 8, "M", 4, 3],
                ["Goleiro Um", 7, "G", 3, 2],
                ["Bruno", 6, "D", 2, 3],
            ]
        ]

        texto = construir_texto_compartilhamento_resultado(times=times)

        self.assertEqual(
            texto,
            "*Time 1:*\nAna\nBruno\n(G) Goleiro Um\n",
        )

    def test_compartilhamento_preserva_capitao_e_marca_goleiro(self) -> None:
        from ui.result_view import construir_texto_compartilhamento_resultado

        times = [
            [
                ["Ana", 8, "M", 4, 3, True],
                ["Goleiro Um", 7, "G", 3, 2, False],
            ]
        ]

        texto = construir_texto_compartilhamento_resultado(times=times)

        self.assertEqual(
            texto,
            "*Time 1:*\nAna (C)\n(G) Goleiro Um\n",
        )

    def test_ordem_visual_exibe_goleiro_por_ultimo(self) -> None:
        from ui.result_view import ordenar_jogadores_do_time

        time = [
            ["Ana", 8, "M", 4, 3],
            ["Goleiro Um", 7, "G", 3, 2],
            ["Carlos", 9, "A", 4, 4],
            ["Bruno", 6, "D", 2, 3],
        ]

        ordenar_jogadores_do_time(time)

        self.assertEqual([jogador[0] for jogador in time], ["Bruno", "Ana", "Carlos", "Goleiro Um"])

    def test_compartilhamento_com_multiplos_times_mantem_goleiro_no_final(self) -> None:
        from ui.result_view import construir_texto_compartilhamento_resultado

        times = [
            [["Goleiro Um", 7, "G", 3, 2], ["Ana", 8, "M", 4, 3]],
            [["Bruno", 6, "D", 2, 3], ["Goleiro Dois", 7, "G", 3, 2, True]],
        ]

        texto = construir_texto_compartilhamento_resultado(times=times)

        self.assertEqual(
            texto,
            "*Time 1:*\nAna\n(G) Goleiro Um\n\n*Time 2:*\nBruno\n(G) Goleiro Dois (C)\n",
        )

    def test_exemplo_real_tres_times_goleiro_ultimo_e_capitao_mantido(self) -> None:
        from ui.result_view import construir_texto_compartilhamento_resultado

        def jogador(nome, posicao="M", capitao=False):
            return [nome, 7, posicao, 3, 3, capitao]

        times = [
            [
                jogador("Jp", "G"),
                jogador("Garrafa"),
                jogador("Hugo", capitao=True),
                jogador("Cleiton"),
                jogador("Heitor"),
                jogador("Wesley"),
            ],
            [
                jogador("Batalha", "G"),
                jogador("Mateus Pizuim"),
                jogador("Vitor", capitao=True),
                jogador("Tulio"),
                jogador("Nico"),
                jogador("Bernardo"),
            ],
            [
                jogador("Maurício Jr", "G"),
                jogador("Weverton", capitao=True),
                jogador("Douglas"),
                jogador("Clauzio"),
                jogador("Otávio"),
                jogador("Hiury"),
            ],
        ]

        esperado = (
            "*Time 1:*\n"
            "Garrafa\nHugo (C)\nCleiton\nHeitor\nWesley\n(G) Jp\n\n"
            "*Time 2:*\n"
            "Mateus Pizuim\nVitor (C)\nTulio\nNico\nBernardo\n(G) Batalha\n\n"
            "*Time 3:*\n"
            "Weverton (C)\nDouglas\nClauzio\nOtávio\nHiury\n(G) Maurício Jr\n"
        )

        self.assertEqual(construir_texto_compartilhamento_resultado(times=times), esperado)

        # Mesmo um sorteio histórico com texto de cópia antigo deve permitir
        # reconstruir a apresentação correta usando os jogadores salvos.
        historico = {
            "texto_compartilhar": "*Time 1:*\n(G) Jp\nGarrafa\n",
            "payload_resultado": {"times": times},
        }
        self.assertEqual(
            construir_texto_compartilhamento_resultado(
                times=historico["payload_resultado"]["times"]
            ),
            esperado,
        )
