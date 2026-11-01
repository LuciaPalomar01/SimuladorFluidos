class EmisorBase:
    """Clase base (interfaz)."""
    def emitir(self, *args, **kwargs):
        """Debe devolver cuántas partículas se han emitido."""
        raise NotImplementedError
